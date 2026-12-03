// Fixed-profile MobileNetV1-0.25 engine, 128x128 RGB.
// All memories have registered reads. 128 9x8 MACs (16 lanes x 8 pixels),
// no floating point.
//
// Lanes and pixels: each MAC cycle computes 16 consecutive output channels
// (ch .. ch+15; the first CONV_2D and DEPTHWISE have 8, the 4-class FC 4) of
// 8 output pixels (n0 .. n0+7 in row-major order, n0 a multiple of 8; MEAN
// and FC have one output pixel, slot 0).  The 8 pixel slots share one
// 128-bit weight word (16 int8 weights) and each reads its own activations:
//   - one broadcast byte to its 16 lanes (CONV_2D, FULLY_CONNECTED), or
//   - one 128-bit activation word holding channels ch..ch+15 (DEPTHWISE, MEAN).
// tools/compile_hardware.py interleaves CONV_2D/FC weights so the lanes'
// weights for one (kernel position, input channel) are consecutive bytes;
// depthwise weights are already [position][channel].
//
// Activation buffers (A: odd layers' outputs, B: even): 8 banks of
// 512 x 128 bits, pixel n of a tensor in bank n%8, row (n/8)*W + c/16 with
// W = max(1, channels/16) words per pixel, byte c%16.  Output pixel slot s
// always writes bank s.  Reads of a layer's 8 pixels hit 8 different banks
// (the address crossbar routes each slot's row to its bank) except in a
// stride-2 DEPTHWISE, whose inputs (columns 2x+kx) fall on 4 banks: those
// layers run each 8-pixel group as two passes of 4 slots (0-3, then 4-7).
// The first CONV_2D reads the raw image instead (cnn_ram: 8 word-interleaved
// dual-port banks): 16 consecutive words per clock hold all 8 slots' bytes
// (6 bytes apart), mapped through the pixel LUT on the way in, so the
// QUANTIZE operator (layer 0) takes no time of its own.
//
// Throughput: one MAC per clock per lane and slot, with no gaps between
// groups.  When a group finishes, each slot's 16 sums go into two shift
// registers that feed two requantizers (lanes 0-7 and 8-15) one lane per clock
// while the next group accumulates.  The 16 requantizers run in lockstep and
// share two qparam/bias lookups (all slots are at the same channels); every
// group spans at least 8 clocks, so the shift registers are empty in time.
// Between layers the whole pipeline drains, since each layer reads the buffer
// the previous one wrote.
//
// Pipeline (edges after the counters issue a MAC):
//   A1  per slot sy, sx; output pixel n0     A2  padding, input pixel index
//   A3  bank and row per slot; image byte address; ROM address register
//   A4  bank address crossbar (buffer / image RAM address registers)
//   M1  BRAM read   M2  BRAM output register / ROM DO_REG
//   M3  slot <- bank word mux, image window rotate; ROM 8:1 group mux
//   M4  byte select (and pixel LUT);   ROM 4:1 mux -> 128-bit weight word
//   M5  operands per lane and slot   M6  product   M7  accumulate
//   M8  last MAC of a group: sums -> requantizer shift registers
// Requantizer R1..R13 (one lane per clock); R13's bytes are stored.
module cnn_core #(
    parameter QPARAM_FILE="qparams.mem", BIAS_FILE="biases.mem", PIXEL_FILE="pixels.mem"
)(
    input wire clk, reset, start, abort,
    output reg busy, done,
    output reg [31:0] cycles,
    output reg [1:0] class_id,
    output reg signed [7:0] scores [0:3],
    // image RAM (cnn_ram): both ports of its 8 banks, 2-clock reads
    output reg [7:0][10:0] image_a_addr, image_b_addr,
    input wire [7:0][31:0] image_a_q, image_b_q,
    // weight ROM (5-clock latency, {word w+1, word w})
    output reg [17:0] param_addr, input wire [127:0] param_q
);
    localparam IDLE=0, LOAD=1, PREP1=2, PREP2=3, PREP3=4, RUN=5, WAIT=7, FINISH=8;
    reg [3:0] state;
    reg [4:0] layer;
    // layer profile (cnn_profile.vh)
    // kind, oz, clo, chi feed all 16 requantizers: replicate them
    (* max_fanout = 16 *) reg [2:0] kind;
    reg [1:0] src_bank,dst_bank,kh,kw,stride,pady,padx;
    reg [7:0] ih,iw,oh,ow;
    reg [8:0] ic,oc;
    reg signed [8:0] iz;
    (* max_fanout = 16 *) reg signed [8:0] oz,clo,chi;
    reg [17:0] wbase,bbase;
    reg [11:0] qbase;
    reg [3:0] lgiw,lgic,lgow,lgoc;
    // derived per layer (PREP1..PREP3)
    reg [7:0] cimax;
    reg [1:0] kxm,kym;
    reg [6:0] xlast,ylast;
    reg [8:0] chlast;
    reg [3:0] nl;                    // lanes per requantizer (8, FC 4)
    reg [11:0] nmac;                 // MACs per group
    reg [2:0] gapn;                  // idle clocks after each group (none here)
    reg [17:0] wstep,wgstep;
    reg is3;                         // the RGB input conv (reads the image RAM)
    reg halfm;                       // two passes of 4 slots (stride-2 DEPTHWISE)
    reg single;                      // one output pixel (MEAN, FC)
    reg ow4;                         // 4-wide output: slots 0-3 row y, 4-7 row y+1
    reg lanes16;                     // lanes 8-15 used (16+ output channels)
    reg [3:0] lgwi,lgwo;             // log2 words per pixel, input / output
    wire word_mode = kind==2 || kind==3;     // per-lane activations
    wire spatial = kind==1 || kind==2;

    // ---------------- issue counters ----------------
    reg [6:0] y,x0;
    reg half;
    reg [8:0] ch;
    reg [1:0] ky,kx;
    reg [7:0] ci;
    reg [2:0] gap;
    reg first;
    reg [17:0] wptr,gbase;
    wire end_ci = ci==cimax, end_kx = kx==kxm, end_ky = ky==kym;
    wire end_grp = end_ci && end_kx && end_ky;
    wire end_ch = ch==chlast, end_half = !halfm || half;
    wire end_x = x0==xlast, end_y = y==ylast;
    wire issue = busy && state==RUN && gap==0;
    wire [17:0] next_gbase = end_ch ? wbase : gbase+wgstep;
    wire [7:0] gmask = single ? 8'h01 : !halfm ? 8'hff : half ? 8'hf0 : 8'h0f;

    // ---------------- address pipeline A1..A4 ----------------
    reg a1_v,a1_first,a1_last; reg [7:0] a1_mask;
    reg signed [8:0] a1_sy [0:7], a1_sx [0:7];
    reg [11:0] a1_n0; reg [7:0] a1_ci; reg [8:0] a1_ch; reg [17:0] a1_w;
    reg a2_v,a2_first,a2_last; reg [7:0] a2_mask,a2_pad;
    reg [13:0] a2_in [0:7];          // input pixel index per slot
    reg [11:0] a2_n0; reg [7:0] a2_ci; reg [8:0] a2_ch; reg [17:0] a2_w;
    reg a3_v,a3_first,a3_last; reg [7:0] a3_mask,a3_pad;
    reg [2:0] a3_bank [0:7];
    reg [8:0] a3_row [0:7];
    reg [15:0] a3_b0;                // first CONV_2D: slot 0's image byte address
    reg [11:0] a3_n0; reg [8:0] a3_ch; reg [3:0] a3_cb; reg a3_wh;
    reg a4_v,a4_first,a4_last; reg [7:0] a4_mask,a4_pad;
    reg [7:0][2:0] a4_bank;
    reg [2:0] a4_rot; reg [1:0] a4_o;
    reg [11:0] a4_n0; reg [8:0] a4_ch; reg [3:0] a4_cb; reg a4_wh;
    reg [8:0] rd_addr [0:7];         // activation bank read rows

    // ---------------- MAC pipeline M1..M8 ----------------
    // p_*[k]: the MAC whose addresses were in A4 k edges ago
    reg p_v [1:7], p_first [1:7], p_last [1:7], p_wh [1:7];
    reg [7:0] p_mask [1:7], p_pad [1:7];
    reg [7:0][2:0] p_bank [1:3];
    reg [2:0] p_rot [1:2];
    reg [1:0] p_o [1:3];
    reg [3:0] p_cb [1:3];
    reg [11:0] p_n0 [1:7];
    reg [8:0] p_ch [1:7];
    // activation buffers: 8 banks x 512 x 128 bits each (64 KiB per buffer)
    wire st_v;
    reg [8:0] st_addr;
    reg [15:0] st_be;
    reg [127:0] st_data [0:7];
    reg [7:0] st_mask;
    reg [127:0] aq1 [0:7], aq2 [0:7], bq1 [0:7], bq2 [0:7];
    for(genvar b=0;b<8;b=b+1) begin : buf_bank
        (* ram_style="block" *) reg [127:0] amem [0:511];
        (* ram_style="block" *) reg [127:0] bmem [0:511];
        always @(posedge clk) begin
            for(integer k=0;k<16;k=k+1)
                if(st_v && st_mask[b] && dst_bank==1 && st_be[k]) amem[st_addr][k*8 +: 8] <= st_data[b][k*8 +: 8];
        end
        always @(posedge clk) begin
            for(integer k=0;k<16;k=k+1)
                if(st_v && st_mask[b] && dst_bank==2 && st_be[k]) bmem[st_addr][k*8 +: 8] <= st_data[b][k*8 +: 8];
        end
        // output registers reset to 0 when not the source, so the slot mux
        // can OR the two buffers
        always @(posedge clk) begin
            aq1[b] <= amem[rd_addr[b]];
            if(src_bank!=1) aq2[b] <= 0; else aq2[b] <= aq1[b];
        end
        always @(posedge clk) begin
            bq1[b] <= bmem[rd_addr[b]];
            if(src_bank!=2) bq2[b] <= 0; else bq2[b] <= bq1[b];
        end
    end
    reg [127:0] w3 [0:7], w4 [0:7];          // slot words after M3, M4
    reg [7:0] b4 [0:7];                      // slot bytes after M4
    reg [31:0] win3 [0:11];                  // image window words 0..11
    reg signed [8:0] act_op [0:7][0:15];
    reg signed [7:0] w_op [0:15];
    (* use_dsp = "yes" *) reg signed [16:0] prod [0:7][0:15];
    (* use_dsp = "yes" *) reg signed [31:0] acc [0:7][0:15];

    // ---------------- requantizer feed ----------------
    reg signed [31:0] sr [0:7][0:1][0:7];   // [slot][lanes 0-7 / 8-15][lane]
    reg [3:0] fcnt;                  // lanes still to feed
    reg [2:0] fl;
    reg [7:0] f_mask; reg [11:0] f_n0; reg [8:0] f_ch;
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
    reg [7:0] r_mask [1:13];
    reg [8:0] r_wa [1:13];           // store row
    reg [11:0] r_n0 [1:13];          // for the testbench: output pixel, channel
    reg [8:0] r_ch [1:13];
    reg [11:0] r1_q0,r1_q1;          // qparams/biases index, lanes 0-7 / 8-15
    reg [39:0] r2_qp [0:1];
    reg signed [31:0] r2_bias [0:1];
    reg signed [31:0] r1_acc [0:7][0:1], r2_acc [0:7][0:1];
    wire signed [7:0] fb [0:7][0:1]; // R13 bytes per slot and lane half
    reg signed [7:0] stage_scores [0:3];
    for(genvar s=0;s<8;s=s+1) begin : rq_slot
        for(genvar h=0;h<2;h=h+1) begin : rq_half
            cnn_requant rq(.clk(clk),.kind(kind),.oz(oz),.clo(clo),.chi(chi),
                .acc(r2_acc[s][h]),.qp(r2_qp[h]),.bias(r2_bias[h]),.final_byte(fb[s][h]));
        end
    end

    // store: the requantizers' last stage, one byte per slot and lane half
    assign st_v = busy && r_v[13];
    always @* begin
        st_addr = r_wa[13];
        st_mask = r_mask[13];
        st_be = (16'd1 << r_l[13]) | (lanes16 ? 16'd256 << r_l[13] : 16'd0);
        for(integer s=0;s<8;s=s+1)
            for(integer k=0;k<16;k=k+1) st_data[s][k*8 +: 8] = fb[s][k/8];
    end

    // anything still in flight (the next layer must not start before)
    reg pipe_busy;
    always @* begin
        pipe_busy = a1_v || a2_v || a3_v || a4_v || fv;
        for(integer k=1;k<=7;k=k+1) pipe_busy = pipe_busy || p_v[k];
        for(integer k=1;k<=13;k=k+1) pipe_busy = pipe_busy || r_v[k];
    end

    always @(posedge clk) begin
        done <= 0;
        // ======== A1: from the issue counters ========
        a1_v <= issue; a1_first <= first; a1_last <= end_grp; a1_mask <= gmask;
        for(integer s=0;s<8;s=s+1) begin
            reg [6:0] ys,xs;
            ys = ow4 ? y + 7'(s>>2) : y;
            xs = ow4 ? 7'(s&3) : x0 + 7'(s);
            a1_sy[s] <= $signed({1'b0,(stride==2 ? {ys,1'b0} : {1'b0,ys})}) + $signed({7'b0,ky}) - $signed({7'b0,pady});
            a1_sx[s] <= $signed({1'b0,(stride==2 ? {xs,1'b0} : {1'b0,xs})}) + $signed({7'b0,kx}) - $signed({7'b0,padx});
        end
        a1_n0 <= 12'({5'b0,y} << lgow) + 12'(x0);
        a1_ci <= ci; a1_ch <= ch; a1_w <= wptr;
        // ======== A2 ========
        a2_v <= a1_v; a2_first <= a1_first; a2_last <= a1_last; a2_mask <= a1_mask;
        for(integer s=0;s<8;s=s+1) begin
            a2_pad[s] <= spatial &&
                (a1_sy[s]<0 || a1_sx[s]<0 || a1_sy[s]>=$signed({1'b0,ih}) || a1_sx[s]>=$signed({1'b0,iw}));
            a2_in[s] <= kind==3 ? 14'(a1_ci) : kind==4 ? 14'd0 :
                (14'(a1_sy[s][6:0]) << lgiw) + 14'(a1_sx[s][6:0]);
        end
        a2_n0 <= a1_n0; a2_ci <= a1_ci; a2_ch <= a1_ch; a2_w <= a1_w;
        // ======== A3: banks, rows; ROM address ========
        a3_v <= a2_v; a3_first <= a2_first; a3_last <= a2_last; a3_mask <= a2_mask; a3_pad <= a2_pad;
        for(integer s=0;s<8;s=s+1) begin
            a3_bank[s] <= a2_in[s][2:0];
            a3_row[s] <= 9'(a2_in[s][13:3] << lgwi) + 9'((kind==1 || kind==4) ? a2_ci[7:4] : a2_ch[7:4]);
        end
        a3_b0 <= 16'({a2_in[0],1'b0}) + 16'(a2_in[0]) + 16'(a2_ci);
        a3_n0 <= a2_n0; a3_ch <= a2_ch; a3_cb <= a2_ci[3:0]; a3_wh <= a2_w[2];
        param_addr <= a2_w;
        // ======== A4: memory address registers ========
        a4_v <= a3_v; a4_first <= a3_first; a4_last <= a3_last; a4_mask <= a3_mask; a4_pad <= a3_pad;
        for(integer s=0;s<8;s=s+1) a4_bank[s] <= a3_bank[s];
        for(integer b=0;b<8;b=b+1) begin
            reg [8:0] r;
            r = 0;
            for(integer s=0;s<8;s=s+1)
                if(a3_mask[s] && !a3_pad[s] && a3_bank[s]==b) r = r | a3_row[s];
            rd_addr[b] <= r;
        end
        begin : image_window
            // 16 words W0.. W0+15 (W0 = byte address / 4): bank b holds the
            // window's words at rows base + (b < W0%8) (port A) and +1 (B)
            reg [13:0] w0;
            reg [10:0] ra;
            w0 = a3_b0[15:2];
            for(integer b=0;b<8;b=b+1) begin
                ra = w0[13:3] + 11'(b < w0[2:0]);
                image_a_addr[b] <= ra < 1536 ? ra : 11'd0;
                image_b_addr[b] <= ra+1 < 1536 ? ra+11'd1 : 11'd0;
            end
            a4_rot <= w0[2:0]; a4_o <= a3_b0[1:0];
        end
        a4_n0 <= a3_n0; a4_ch <= a3_ch; a4_cb <= a3_cb; a4_wh <= a3_wh;
        // ======== M1..M7 flags ========
        p_v[1] <= a4_v; p_first[1] <= a4_first; p_last[1] <= a4_last; p_wh[1] <= a4_wh;
        p_mask[1] <= a4_mask; p_pad[1] <= a4_pad; p_n0[1] <= a4_n0; p_ch[1] <= a4_ch;
        p_bank[1] <= a4_bank; p_rot[1] <= a4_rot; p_o[1] <= a4_o; p_cb[1] <= a4_cb;
        for(integer k=2;k<=7;k=k+1) begin
            p_v[k] <= p_v[k-1]; p_first[k] <= p_first[k-1]; p_last[k] <= p_last[k-1]; p_wh[k] <= p_wh[k-1];
            p_mask[k] <= p_mask[k-1]; p_pad[k] <= p_pad[k-1]; p_n0[k] <= p_n0[k-1]; p_ch[k] <= p_ch[k-1];
        end
        p_bank[2] <= p_bank[1]; p_bank[3] <= p_bank[2];
        p_rot[2] <= p_rot[1];
        p_o[2] <= p_o[1]; p_o[3] <= p_o[2];
        p_cb[2] <= p_cb[1]; p_cb[3] <= p_cb[2];
        // M3: each slot takes its bank's word (BRAM data after M2 belongs to
        // p_*[2]); the image window is rotated into order
        for(integer s=0;s<8;s=s+1) w3[s] <= aq2[p_bank[2][s]] | bq2[p_bank[2][s]];
        for(integer k=0;k<12;k=k+1)
            win3[k] <= k<8 ? image_a_q[(p_rot[2]+k)&7] : image_b_q[(p_rot[2]+k)&7];
        // M4: the slot's byte: input channel ci%16 of its word, or (first
        // CONV_2D) image byte o + 6*slot through the pixel LUT
        for(integer s=0;s<8;s=s+1) begin
            reg [5:0] j;
            j = 6'(p_o[3]) + 6'(6*s);
            w4[s] <= w3[s];
            b4[s] <= is3 ? pixels[win3[j>>2][(j&3)*8 +: 8]] : w3[s][p_cb[3]*8 +: 8];
        end
        // M5: operands (p_*[4]).  MEAN: int8 + 128 times 1; otherwise
        // int8 - input zero point times the weight; 0 in the padding.
        for(integer l=0;l<16;l=l+1) begin
            reg [7:0] wb;
            wb = kind==4 ? (l<4 ? param_q[(p_wh[4] ? 32 : 0) + l*8 +: 8] : 8'd0) : param_q[l*8 +: 8];
            w_op[l] <= kind==3 ? 8'sd1 : $signed(wb);
        end
        for(integer s=0;s<8;s=s+1)
            for(integer l=0;l<16;l=l+1) begin
                reg [7:0] a;
                a = word_mode ? w4[s][l*8 +: 8] : b4[s];
                act_op[s][l] <= p_pad[4][s] ? 9'sd0 : kind==3 ? $signed(a) + 9'sd128 : $signed(a) - iz;
            end
        // M6: products (p_*[5]);  M7: accumulate (p_*[6]), a group's first
        // MAC loads instead of adding
        for(integer s=0;s<8;s=s+1)
            for(integer l=0;l<16;l=l+1) begin
                prod[s][l] <= act_op[s][l]*w_op[l];
                acc[s][l] <= (p_first[6] ? 32'sd0 : acc[s][l]) + prod[s][l];
            end
        // ======== M8: finished group -> requantizer shift registers ========
        if(p_v[7] && p_last[7]) begin
            for(integer s=0;s<8;s=s+1)
                if(p_mask[7][s])
                    for(integer h=0;h<2;h=h+1)
                        for(integer l=0;l<8;l=l+1) sr[s][h][l] <= acc[s][h*8+l];
            fcnt <= nl; fl <= 0; f_mask <= p_mask[7]; f_n0 <= p_n0[7]; f_ch <= p_ch[7];
        end else if(fv) begin
            for(integer s=0;s<8;s=s+1)
                for(integer h=0;h<2;h=h+1)
                    for(integer l=0;l<7;l=l+1) sr[s][h][l] <= sr[s][h][l+1];
            fcnt <= fcnt-1; fl <= fl+1;
        end
        // ======== requantizer R1, R2 (the rest is in cnn_requant) ========
        r_v[1] <= fv; r_l[1] <= fl; r_mask[1] <= f_mask; r_n0[1] <= f_n0; r_ch[1] <= f_ch;
        r_wa[1] <= 9'(f_n0[11:3] << lgwo) + 9'(f_ch[7:4]);
        for(integer k=2;k<=13;k=k+1) begin
            r_v[k] <= r_v[k-1]; r_l[k] <= r_l[k-1]; r_mask[k] <= r_mask[k-1];
            r_wa[k] <= r_wa[k-1]; r_n0[k] <= r_n0[k-1]; r_ch[k] <= r_ch[k-1];
        end
        r1_q0 <= qbase + 12'(f_ch) + 12'(fl);
        r1_q1 <= qbase + 12'(f_ch) + 12'd8 + 12'(fl);
        r2_qp[0] <= qparams[r1_q0]; r2_bias[0] <= biases[r1_q0];
        r2_qp[1] <= qparams[r1_q1]; r2_bias[1] <= biases[r1_q1];
        for(integer s=0;s<8;s=s+1)
            for(integer h=0;h<2;h=h+1) begin
                r1_acc[s][h] <= sr[s][h][0];
                r2_acc[s][h] <= r1_acc[s][h];
            end
        if(st_v && layer==29) stage_scores[r_l[13][1:0]] <= fb[0][0];   // oc==4, slot 0

        if (reset || abort) begin
            busy<=0; state<=IDLE;
            a1_v<=0; a2_v<=0; a3_v<=0; a4_v<=0; fcnt<=0;
            for(integer k=1;k<=7;k=k+1) p_v[k]<=0;
            for(integer k=1;k<=13;k=k+1) r_v[k]<=0;
            if(reset) begin
                cycles<=0; layer<=0; class_id<=0;
                for (integer i=0;i<4;i=i+1) scores[i]<=0;
            end
        end else begin
            if (busy) cycles<=cycles+1;
            case(state)
                // layer 0 (QUANTIZE) is folded into the first CONV_2D's reads
                IDLE: if(start) begin busy<=1; cycles<=0; layer<=1; state<=LOAD; end
                LOAD: begin
                    `include "cnn_profile.vh"
                    state<=PREP1;
                end
                PREP1: begin
                    cimax <= kind==2 ? 8'd0 : kind==3 ? 8'd15 : 8'(ic-1);
                    kxm <= kw-1; kym <= kh-1;
                    single <= kind==3 || kind==4;
                    ow4 <= ow==4;
                    halfm <= kind==2 && stride==2;
                    lanes16 <= oc>=16 && kind!=4;
                    chlast <= oc<=16 ? 9'd0 : oc-9'd16;
                    nl <= kind==4 ? 4'd4 : 4'd8;
                    is3 <= ic==3;
                    lgwi <= lgic>4 ? lgic-4'd4 : 4'd0;
                    lgwo <= lgoc>4 ? lgoc-4'd4 : 4'd0;
                    y<=0; x0<=0; half<=0; ch<=0; ky<=0; kx<=0; ci<=0; gap<=0; first<=1;
                    wptr<=wbase; gbase<=wbase;
                    state<=PREP2;
                end
                PREP2: begin
                    nmac <= (kh==3 ? 12'd9 : 12'd1)*(cimax+12'd1);
                    wstep <= kind==2 ? 18'(oc) : kind==4 ? 18'd4 : oc<16 ? 18'd8 : 18'd16;
                    xlast <= single || ow4 ? 7'd0 : 7'(ow-8);
                    ylast <= single ? 7'd0 : ow4 ? 7'(oh-2) : 7'(oh-1);
                    state<=PREP3;
                end
                PREP3: begin
                    wgstep <= kind==2 ? 18'd16 : 18'(nmac)*wstep;
                    gapn <= nmac<8 ? 3'(4'd8-nmac[3:0]) : 3'd0;
                    state<=RUN;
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
                            if(!end_ch) ch<=ch+16;
                            else begin
                                ch<=0;
                                if(!end_half) half<=1;
                                else begin
                                    half<=0;
                                    if(!end_x) x0<=x0+8;
                                    else begin
                                        x0<=0;
                                        if(!end_y) y<=ow4 ? y+2 : y+1;
                                        else state<=WAIT;
                                    end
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
`ifndef SYNTHESIS
    // the shift registers must be empty (or on their last lane) when a group ends
    always @(posedge clk) if(!reset && p_v[7] && p_last[7] && fcnt>1)
        $fatal(1,"cnn_core: requantizer feed overrun (layer %0d)",layer);
`endif
endmodule

// One requantizer lane: R3..R13 of the pipeline (R1, R2 are in cnn_core,
// which looks up the per-channel multiplier/shift and bias once for all
// slots).  final_byte is the stored int8.
module cnn_requant(
    input wire clk,
    input wire [2:0] kind,
    input wire signed [8:0] oz, clo, chi,
    input wire signed [31:0] acc,    // R2
    input wire [39:0] qp,            // R2
    input wire signed [31:0] bias,   // R2
    output reg signed [7:0] final_byte
);
    reg signed [31:0] r3_ab;
    reg [11:0] pool [3:11];
    // The shift and multiplier are the same in the 8 requantizers of a lane
    // half; keep each instance's own copy (merged, one register would drive
    // all 8 shifters across the die).
    (* dont_touch = "true" *) reg [5:0] sc [3:9];
    (* dont_touch = "true" *) reg signed [31:0] r3_q;
    reg signed [33:0] p00,p01,p10,p11;
    reg signed [63:0] s1,s2,product,rounded;
    reg signed [31:0] high7,high,t9,scaled,biased;
    (* dont_touch = "true" *) reg signed [31:0] mask8,mask9;
    reg signed [31:0] rem9,thr9;
    reg [11:0] pool_round;
    always @(posedge clk) begin
        // R3: bias (MEAN has none)
        r3_ab <= acc + (kind==3 ? 32'sd0 : bias);
        r3_q <= qp[31:0]; sc[3] <= -$signed(qp[39:32]); pool[3] <= acc[11:0];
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
    end
endmodule
