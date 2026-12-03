// Fixed-profile MobileNetV1-0.25 engine, 128x128 RGB.
// All memories have registered reads. Eight 9x8 MAC lanes, no floating point.
//
// Lanes: each output position is computed in groups of LANES=8 consecutive
// output channels (ch .. ch+7; the 4-class FC uses lanes 0..3).  Per MAC
// cycle the lanes share one 64-bit weight-ROM word (8 int8 weights) and either
//   - one broadcast activation byte (CONV_2D, FULLY_CONNECTED), or
//   - one activation word holding channels ch..ch+7 (DEPTHWISE, MEAN).
// tools/compile_hardware.py interleaves CONV_2D/FC weights so the lanes'
// weights for one (kernel position, input channel) are one aligned word;
// depthwise weights are already [position][channel].
//
// Throughput: one MAC per clock, with no gaps between output groups.  The
// counters issue the next group's first MAC right after the previous group's
// last.  Biases are not preloaded: the accumulators start from zero and the
// requantizer adds the bias (LUT ROM, indexed like qparams).  When a group's
// last MAC has been accumulated, the eight sums are copied into a shift
// register that feeds the requantizer one lane per clock while the next
// group accumulates. Every group spans at least 8 clocks, so the shift register
// is always empty in time. Between layers the whole pipeline drains, since each layer reads
// the buffer the previous one wrote.
//
// Pipeline (edges after the counters issue a MAC):
//   A1  sy, sx, padding, y*ow+x        A2  sy*iw+sx, output address
//   A3  source/weight addresses (memory address registers)
//   M1  BRAM read   M2  BRAM output register (activations) / ROM DO_REG
//   M3  activation byte/word select, ROM 8:1 group mux
//   M4  activation delay,             ROM 7:1 mux -> 64-bit weight word
//   M5  operands per lane   M6  product   M7  accumulate
//   M8  last MAC of a group: sums -> requantizer shift register
// Requantizer R1..R13 (one lane per clock); R13's byte is stored.
// Layer 0 (QUANTIZE) maps the raw image one 32-bit word per clock through
// the pixel LUT and writes it back through the image RAM's host port.
module cnn_core #(
    parameter QPARAM_FILE="qparams.mem", BIAS_FILE="biases.mem", PIXEL_FILE="pixels.mem"
)(
    input wire clk, reset, start, abort,
    output reg busy, done,
    output reg [31:0] cycles,
    output reg [1:0] class_id,
    output reg signed [7:0] scores [0:3],
    // image RAM: engine read port (2-clock latency) and, for layer 0, the
    // host port (wb_cnn hands it over while busy)
    output reg [17:0] image_addr, input wire [31:0] image_q,
    output reg image_we, output reg [17:0] image_waddr, output reg [31:0] image_wdata,
    // weight ROM (4-clock latency)
    output reg [17:0] param_addr, input wire [63:0] param_q,
    // simulation trace: trace_bytes bytes (1, or 4 for layer 0) in trace_data
    output wire trace_valid, output wire [4:0] trace_layer,
    output wire [15:0] trace_addr, output wire [2:0] trace_bytes, output wire [31:0] trace_data
);
    localparam IDLE=0, LOAD=1, PREP1=2, PREP2=3, PREP3=4, RUN=5, RUN0=6, WAIT=7, FINISH=8;
    reg [3:0] state;
    reg [4:0] layer;
    // layer profile (cnn_profile.vh)
    reg [2:0] kind;
    reg [1:0] src_bank,dst_bank,kh,kw,stride,pady,padx;
    reg [7:0] ih,iw,oh,ow;
    reg [8:0] ic,oc;
    reg signed [8:0] iz,oz,clo,chi;
    reg [17:0] wbase,bbase;
    reg [11:0] qbase;
    reg [3:0] lgiw,lgic,lgow,lgoc;
    // derived per layer (PREP1/PREP2)
    reg [7:0] cimax;
    reg [1:0] kxm,kym;
    reg [5:0] ohm1,owm1;
    reg [8:0] chlast;
    reg [3:0] nl;                    // lanes fed to the requantizer (8, FC 4)
    reg [11:0] nmac;                 // MACs per group
    reg [2:0] gapn;                  // idle clocks after each group (MEAN)
    reg [17:0] wstep,wgstep;
    reg is3;                         // the RGB input conv (ic == 3)
    wire word_mode = kind==2 || kind==3;     // per-lane activations

    // ---------------- issue counters ----------------
    reg [5:0] y,x;
    reg [8:0] ch;
    reg [1:0] ky,kx;
    reg [7:0] ci;
    reg [2:0] gap;
    reg first;
    reg [17:0] wptr,gbase;
    wire end_ci = ci==cimax, end_kx = kx==kxm, end_ky = ky==kym;
    wire end_grp = end_ci && end_kx && end_ky;
    wire end_ch = ch==chlast, end_x = x==owm1, end_y = y==ohm1;
    wire issue = busy && state==RUN && gap==0;
    wire [17:0] next_gbase = end_ch ? wbase : gbase+wgstep;

    // ---------------- address pipeline A1..A3 ----------------
    reg a1_v,a1_first,a1_last,a1_pad;
    reg signed [8:0] a1_sy,a1_sx;
    reg [11:0] a1_yx;
    reg [7:0] a1_ci; reg [8:0] a1_ch; reg [17:0] a1_w;
    reg a2_v,a2_first,a2_last,a2_pad;
    reg [13:0] a2_row;
    reg [15:0] a2_ob;
    reg [7:0] a2_ci; reg [8:0] a2_ch; reg [17:0] a2_w;
    reg a3_v,a3_first,a3_last,a3_pad;
    reg [15:0] src_addr;
    reg [2:0] a3_sel;
    reg [15:0] a3_ob; reg [8:0] a3_ch;

    // ---------------- MAC pipeline M1..M8 ----------------
    // p_*[k]: the MAC whose addresses were in A3 k edges ago
    reg p_v [1:7], p_first [1:7], p_last [1:7], p_pad [1:7], p_half [1:7];
    reg [2:0] p_sel [1:7];
    reg [15:0] p_ob [1:7];
    reg [8:0] p_ch [1:7];
    // activation buffers: 8 byte lanes per 64-bit word (64 KiB, 32 KiB)
    reg st_we;
    reg [15:0] st_addr;
    reg [7:0] st_data;
    wire [7:0] st_be = 8'd1 << st_addr[2:0];
    (* ram_style="block" *) reg [63:0] amem [0:8191];
    (* ram_style="block" *) reg [63:0] bmem [0:4095];
    reg [63:0] aq1,aq2,bq1,bq2;
    always @(posedge clk) begin
        for(integer b=0;b<8;b=b+1) if(st_we && dst_bank==1 && st_be[b]) amem[st_addr[15:3]][b*8 +: 8] <= st_data;
    end
    always @(posedge clk) begin
        for(integer b=0;b<8;b=b+1) if(st_we && dst_bank==2 && st_be[b]) bmem[st_addr[14:3]][b*8 +: 8] <= st_data;
    end
    always @(posedge clk) begin
        aq1 <= amem[src_addr[15:3]]; aq2 <= aq1;
        bq1 <= bmem[src_addr[14:3]]; bq2 <= bq1;
    end
    wire [63:0] src_word = src_bank==1 ? aq2 : src_bank==2 ? bq2 : {32'b0,image_q};
    wire [7:0] src_byte = src_word[p_sel[2]*8 +: 8];
    reg [7:0] lane3 [0:7], lane4 [0:7];      // activation bytes after M3, M4
    reg signed [8:0] act_op [0:7];
    reg signed [7:0] w_op [0:7];
    reg signed [16:0] prod [0:7];
    reg signed [31:0] acc [0:7];

    // ---------------- requantizer feed ----------------
    reg signed [31:0] sr [0:7];
    reg [3:0] fcnt;                  // lanes still to feed
    reg [2:0] fl;
    reg [15:0] f_ob; reg [8:0] f_ch;
    wire fv = fcnt!=0;

    // LUT ROMs preserve scarce block RAM for weights and MicroBlaze memory.
    (* rom_style="distributed" *) reg [39:0] qparams [0:2739];
    (* rom_style="distributed" *) reg [31:0] biases [0:2739];
    reg [7:0] pixels [0:255];
    initial begin
        $readmemh(QPARAM_FILE,qparams);
        $readmemh(BIAS_FILE,biases);
        $readmemh(PIXEL_FILE,pixels);
    end

    // ---------------- requantization pipeline R1..R13 ----------------
    reg r_v [1:13];
    reg [2:0] r_l [1:13];
    reg [15:0] r_ob [1:13];
    reg [11:0] r1_q;                 // qparams/biases index
    reg signed [31:0] r1_acc, r2_acc, r3_ab;
    reg [39:0] r2_qp;
    reg signed [31:0] r2_bias;
    reg [11:0] pool [3:11];
    reg [5:0] sc [3:9];
    reg signed [31:0] r3_q;
    reg signed [33:0] p00,p01,p10,p11;
    reg signed [63:0] s1,s2,product,rounded;
    reg signed [31:0] high7,high,t9,scaled,biased;
    reg signed [31:0] mask8,mask9,rem9,thr9;
    reg [11:0] pool_round;
    reg signed [7:0] final_byte;
    reg signed [7:0] stage_scores [0:3];

    // ---------------- layer 0 (QUANTIZE) ----------------
    reg [13:0] pidx;                 // next word to read
    reg q_v [0:3];
    reg [13:0] q_i [0:3];
    reg [31:0] pix3;

    assign trace_valid = busy && (st_we || image_we);
    assign trace_layer = layer;
    assign trace_addr = image_we ? image_waddr[15:0] : st_addr;
    assign trace_bytes = image_we ? 3'd4 : 3'd1;
    assign trace_data = image_we ? image_wdata : {24'b0,st_data};

    // anything still in flight (the next layer must not start before)
    reg pipe_busy;
    always @* begin
        pipe_busy = a1_v || a2_v || a3_v || fv || image_we;
        for(integer k=1;k<=7;k=k+1) pipe_busy = pipe_busy || p_v[k];
        for(integer k=1;k<=13;k=k+1) pipe_busy = pipe_busy || r_v[k];
        for(integer k=0;k<=3;k=k+1) pipe_busy = pipe_busy || q_v[k];
    end

    always @(posedge clk) begin
        done <= 0;
        // ======== A1: from the issue counters ========
        a1_v <= issue; a1_first <= first; a1_last <= end_grp;
        a1_sy <= $signed({2'b0,(stride==2 ? {y,1'b0} : {1'b0,y})}) + $signed({7'b0,ky}) - $signed({7'b0,pady});
        a1_sx <= $signed({2'b0,(stride==2 ? {x,1'b0} : {1'b0,x})}) + $signed({7'b0,kx}) - $signed({7'b0,padx});
        a1_yx <= ({6'b0,y} << lgow) + x;
        a1_ci <= ci; a1_ch <= ch; a1_w <= wptr;
        // ======== A2 ========
        a2_v <= a1_v; a2_first <= a1_first; a2_last <= a1_last;
        a2_pad <= (kind==1 || kind==2) &&
            (a1_sy<0 || a1_sx<0 || a1_sy>=$signed({1'b0,ih}) || a1_sx>=$signed({1'b0,iw}));
        a2_row <= ({6'b0,a1_sy[6:0]} << lgiw) + a1_sx[6:0];
        a2_ob <= ({4'b0,a1_yx} << lgoc) + a1_ch;
        a2_ci <= a1_ci; a2_ch <= a1_ch; a2_w <= a1_w;
        // ======== A3: memory addresses ========
        a3_v <= a2_v; a3_first <= a2_first; a3_last <= a2_last; a3_pad <= a2_pad;
        a3_ob <= a2_ob; a3_ch <= a2_ch;
        param_addr <= a2_w;
        begin : srcaddr
            reg [15:0] s;
            if(kind==4) s = a2_ci;
            else if(kind==3) s = ({8'b0,a2_ci} << lgic) + a2_ch;
            else if(is3) s = a2_row*3 + a2_ci;
            else if(kind==2) s = ({2'b0,a2_row} << lgic) + a2_ch;
            else s = ({2'b0,a2_row} << lgic) + a2_ci;
            if(a2_pad) s = 0;
            src_addr <= s;
            a3_sel <= src_bank==0 ? {1'b0,s[1:0]} : s[2:0];
            if(state!=RUN0) image_addr <= {2'b0,s};
        end
        // ======== M1..M7 flags ========
        p_v[1] <= a3_v; p_first[1] <= a3_first; p_last[1] <= a3_last; p_pad[1] <= a3_pad;
        p_half[1] <= param_addr[2]; p_sel[1] <= a3_sel; p_ob[1] <= a3_ob; p_ch[1] <= a3_ch;
        for(integer k=2;k<=7;k=k+1) begin
            p_v[k] <= p_v[k-1]; p_first[k] <= p_first[k-1]; p_last[k] <= p_last[k-1];
            p_pad[k] <= p_pad[k-1]; p_half[k] <= p_half[k-1]; p_sel[k] <= p_sel[k-1];
            p_ob[k] <= p_ob[k-1]; p_ch[k] <= p_ch[k-1];
        end
        // M3: activation select (BRAM data after M2 belongs to p_*[2])
        for(integer l=0;l<8;l=l+1) lane3[l] <= word_mode ? src_word[l*8 +: 8] : src_byte;
        // M4: delay to meet the ROM word
        for(integer l=0;l<8;l=l+1) lane4[l] <= lane3[l];
        // M5: operands (p_*[4]).  MEAN: int8 + 128 times 1; otherwise
        // int8 - input zero point times the weight (0 in the padding).
        for(integer l=0;l<8;l=l+1) begin
            reg [7:0] wb;
            wb = kind==4 ? (l<4 ? param_q[(p_half[4] ? 32 : 0) + l*8 +: 8] : 8'd0) : param_q[l*8 +: 8];
            act_op[l] <= kind==3 ? $signed(lane4[l]) + 9'sd128 : $signed(lane4[l]) - iz;
            w_op[l] <= kind==3 ? 8'sd1 : p_pad[4] ? 8'sd0 : $signed(wb);
        end
        // M6: products (p_*[5]);  M7: accumulate (p_*[6]), a group's first
        // MAC loads instead of adding
        for(integer l=0;l<8;l=l+1) prod[l] <= act_op[l]*w_op[l];
        for(integer l=0;l<8;l=l+1) acc[l] <= (p_first[6] ? 32'sd0 : acc[l]) + prod[l];
        // ======== M8: finished group -> requantizer shift register ========
        if(p_v[7] && p_last[7]) begin
            for(integer l=0;l<8;l=l+1) sr[l] <= acc[l];
            fcnt <= nl; fl <= 0; f_ob <= p_ob[7]; f_ch <= p_ch[7];
        end else if(fv) begin
            for(integer l=0;l<7;l=l+1) sr[l] <= sr[l+1];
            fcnt <= fcnt-1; fl <= fl+1;
        end
        // ======== requantizer ========
        r_v[1] <= fv; r_l[1] <= fl; r_ob[1] <= f_ob;
        for(integer k=2;k<=13;k=k+1) begin r_v[k] <= r_v[k-1]; r_l[k] <= r_l[k-1]; r_ob[k] <= r_ob[k-1]; end
        r1_q <= qbase+f_ch+fl; r1_acc <= sr[0];
        // R2: per-channel multiplier/shift and bias
        r2_qp <= qparams[r1_q]; r2_bias <= biases[r1_q]; r2_acc <= r1_acc;
        // R3: bias (MEAN has none)
        r3_ab <= r2_acc + (kind==3 ? 32'sd0 : r2_bias);
        r3_q <= r2_qp[31:0]; sc[3] <= -$signed(r2_qp[39:32]); pool[3] <= r2_acc[11:0];
        for(integer k=4;k<=9;k=k+1) sc[k] <= sc[k-1];
        for(integer k=4;k<=11;k=k+1) pool[k] <= pool[k-1];
        // R4: partial products;  R5, R6: their 64-bit sum
        p00 <= $signed({1'b0,r3_ab[15:0]}) * $signed({1'b0,r3_q[15:0]});
        p01 <= $signed({1'b0,r3_ab[15:0]}) * $signed(r3_q[31:16]);
        p10 <= $signed(r3_ab[31:16]) * $signed({1'b0,r3_q[15:0]});
        p11 <= $signed(r3_ab[31:16]) * $signed(r3_q[31:16]);
        s1 <= {{30{p00[33]}},p00} + ($signed({{30{p01[33]}},p01}) <<< 16);
        s2 <= ($signed({{30{p10[33]}},p10}) <<< 16) + ($signed({{30{p11[33]}},p11}) <<< 32);
        product <= s1+s2;
        // R7, R8: rounding offset and shift (sc[6], sc[7]).
        // Depthwise (TFLite's doubling high multiply): (x + nudge) / 2^31
        // truncated toward zero, nudge = x>=0 ? 2^30 : 1-2^30.  For x<0 that
        // is ceil((x+1-2^30)/2^31) = floor((x+2^30)/2^31), the same as x>=0:
        // so both are (x + 2^30) >>> 31, with no negation.
        rounded <= product+(64'sd1 << (kind==2 ? 30 : 30+sc[6]));
        high7 <= rounded >>> (kind==2 ? 31 : 31+sc[7]);
        mask8 <= (32'd1 << sc[7])-1;
        // R9
        high <= high7;
        mask9 <= mask8;
        // R10: depthwise rounding divide by 2^sc (sc[9])
        t9 <= kind==2 ? high >>> sc[9] : high;
        rem9 <= high & mask9;
        thr9 <= (mask9 >> 1)+(high<0 ? 32'sd1 : 32'sd0);
        // R11
        scaled <= t9 + ((kind==2 && rem9>thr9) ? 32'sd1 : 32'sd0);
        // R12: bias offset;  R13: clamp (or MEAN's rounding) -> stored byte
        biased <= scaled+oz;
        // TFLite int8 MEAN at this scale rounds (sum(q + 128) + 9) / 16.
        pool_round <= pool[11]+12'd9;
        if(kind==3) final_byte <= pool_round[11:4]-8'd128;
        else if(biased<clo) final_byte <= clo;
        else if(biased>chi) final_byte <= chi;
        else final_byte <= biased[7:0];
        // ======== layer 0 pipeline ========
        q_v[1] <= q_v[0]; q_i[1] <= q_i[0];
        q_v[2] <= q_v[1]; q_i[2] <= q_i[1];
        q_v[3] <= q_v[2]; q_i[3] <= q_i[2];
        for(integer b=0;b<4;b=b+1) pix3[b*8 +: 8] <= pixels[image_q[b*8 +: 8]];
        image_we <= busy && q_v[3]; image_waddr <= {2'b0,q_i[3],2'b0}; image_wdata <= pix3;
        q_v[0] <= 0;
        if(busy && st_we && layer==29) stage_scores[st_addr[1:0]] <= st_data;   // oc==4, ch==0

        if (reset || abort) begin
            busy<=0; state<=IDLE;
            a1_v<=0; a2_v<=0; a3_v<=0; fcnt<=0; image_we<=0;
            for(integer k=1;k<=7;k=k+1) p_v[k]<=0;
            for(integer k=1;k<=13;k=k+1) r_v[k]<=0;
            for(integer k=0;k<=3;k=k+1) q_v[k]<=0;
            if(reset) begin
                cycles<=0; layer<=0; class_id<=0;
                for (integer i=0;i<4;i=i+1) scores[i]<=0;
            end
        end else begin
            if (busy) cycles<=cycles+1;
            case(state)
                IDLE: if(start) begin busy<=1; cycles<=0; layer<=0; state<=LOAD; end
                LOAD: begin
                    `include "cnn_profile.vh"
                    state<=PREP1;
                end
                PREP1: begin
                    cimax <= kind==2 ? 8'd0 : kind==3 ? 8'd15 : ic-1;
                    kxm <= kw-1; kym <= kh-1;
                    ohm1 <= oh-1; owm1 <= ow-1;
                    chlast <= oc<=8 ? 9'd0 : oc-9'd8;
                    nl <= oc<8 ? oc[3:0] : 4'd8;
                    is3 <= ic==3;
                    y<=0; x<=0; ch<=0; ky<=0; kx<=0; ci<=0; gap<=0; first<=1;
                    wptr<=wbase; gbase<=wbase; pidx<=0;
                    state<=PREP2;
                end
                PREP2: begin
                    nmac <= (kh==3 ? 12'd9 : 12'd1)*(cimax+12'd1);
                    wstep <= kind==2 ? oc : kind==4 ? 18'd4 : 18'd8;
                    state<=PREP3;
                end
                PREP3: begin
                    wgstep <= kind==2 ? 18'd8 : {nmac,3'b0};
                    gapn <= nmac<8 ? 3'(4'd8-nmac[3:0]) : 3'd0;
                    state<=layer==0 ? RUN0 : RUN;
                end
                RUN0: begin
                    // one word per clock: read, LUT, write back (host port)
                    image_addr <= {2'b0,pidx,2'b0};
                    q_v[0] <= 1; q_i[0] <= pidx;
                    pidx <= pidx+1;
                    if(pidx==12287) state<=WAIT;
                end
                RUN: begin
                    if(gap!=0) gap<=gap-1;
                    else begin
                        if(!end_ci) ci<=ci+1;
                        else begin
                            ci<=0;
                            if(!end_kx) kx<=kx+1;
                            else begin kx<=0; if(!end_ky) ky<=ky+1; else ky<=0; end
                        end
                        first <= end_grp;
                        if(!end_grp) wptr<=wptr+wstep;
                        else begin
                            wptr<=next_gbase; gbase<=next_gbase; gap<=gapn;
                            if(!end_ch) ch<=ch+8;
                            else begin
                                ch<=0;
                                if(!end_x) x<=x+1;
                                else begin
                                    x<=0;
                                    if(!end_y) y<=y+1;
                                    else state<=WAIT;
                                end
                            end
                        end
                    end
                end
                // the previous layer's last byte is stored before LOAD
                WAIT: if(!pipe_busy) begin
                    if(layer==29) state<=FINISH;
                    else begin layer<=layer+1; state<=LOAD; end
                end
                FINISH: begin
                    for(integer i=0;i<4;i=i+1) scores[i]<=stage_scores[i];
                    if(stage_scores[0]>=stage_scores[1] && stage_scores[0]>=stage_scores[2] && stage_scores[0]>=stage_scores[3]) class_id<=0;
                    else if(stage_scores[1]>=stage_scores[2] && stage_scores[1]>=stage_scores[3]) class_id<=1;
                    else if(stage_scores[2]>=stage_scores[3]) class_id<=2;
                    else class_id<=3;
                    busy<=0; done<=1; state<=IDLE;
                end
                default: state<=IDLE;
            endcase
        end
    end
    // store: the requantizer's last stage
    always @* begin
        st_we   = busy && r_v[13];
        st_addr = r_ob[13] + r_l[13];
        st_data = final_byte;
    end
`ifndef SYNTHESIS
    // the shift register must be empty (or on its last lane) when a group ends
    always @(posedge clk) if(!reset && p_v[7] && p_last[7] && fcnt>1)
        $fatal(1,"cnn_core: requantizer feed overrun (layer %0d)",layer);
`endif
endmodule
