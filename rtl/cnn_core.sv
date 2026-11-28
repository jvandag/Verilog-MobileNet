// Fixed-profile MobileNetV1-0.25 engine, 64x64 RGB.
// All memories have registered reads. Four 9x8 MAC lanes, no floating point.
//
// Lanes: each output position is computed in groups of LANES=4 consecutive
// output channels (ch .. ch+3); every layer has oc % 4 == 0.  Per MAC cycle
// the four lanes share one weight-ROM word (4 int8 weights) and either
//   - one broadcast activation byte (CONV_2D, FULLY_CONNECTED), or
//   - one activation word holding channels ch..ch+3 (DEPTHWISE, MEAN).
// tools/compile_hardware.py interleaves CONV_2D/FC weights so the 4 lanes'
// weights for one (kernel position, input channel) are one aligned word;
// depthwise weights are already [position][channel].
//
// MAC pipeline (one ISSUE per cycle, valid bits v1..v4):
//   T   ISSUE   source/weight addresses -> source_pointer/weight_pointer
//   T+1 (read)  memories register the operands (1-cycle read latency)
//   T+2 operand act_reg/w_reg per lane (byte select and padding from T)
//   T+3 product prod per lane
//   T+4 acc     acc[l] += prod[l]
// DRAIN waits for the pipeline to empty, FEED pushes the 4 accumulators into
// the requantization pipeline (stages A..G, one lane per cycle), and each
// result byte is stored (and traced) in channel order as it leaves stage G.
// Every layer reads one buffer and writes the other, so the pipelines have no
// read-after-write hazards.
module cnn_core #(
    parameter QPARAM_FILE="qparams.mem", PIXEL_FILE="pixels.mem"
)(
    input wire clk, reset, start, abort,
    output reg busy, done,
    output reg [31:0] cycles,
    output reg [1:0] class_id,
    output reg signed [7:0] scores [0:3],
    output reg [17:0] image_addr, output wire image_we,
    output wire [7:0] image_data, input wire [7:0] image_q,
    output reg [17:0] param_addr, input wire [31:0] param_q,
    output wire trace_valid, output wire [4:0] trace_layer,
    output wire [14:0] trace_addr, output wire [7:0] trace_data
);
    localparam IDLE=0, LOAD=1, INIT=2, BIAS=3, BWAIT=4, BGET=5,
        ISSUE=6, DRAIN=7, NEXT=10,
        PIXEL=11, PWAIT=12, PLUT=13, PSTORE=14, FINISH=15,
        FEED=16, RQWAIT=17, B2=18, B3=19;
    reg [4:0] state;
    reg [4:0] layer;
    reg [2:0] kind;
    reg [1:0] src_bank,dst_bank,kh,kw,stride,pady,padx;
    reg [6:0] ih,iw,oh,ow;
    reg [8:0] ic,oc;
    reg signed [8:0] iz,oz,clo,chi;
    reg [17:0] wbase,bbase;
    reg [11:0] qbase;
    reg [3:0] lgiw,lgic,lgow,lgoc;
    reg [5:0] y,x;
    reg [8:0] ch;            // first channel of the lane group (multiple of 4)
    reg [7:0] ci;
    reg [1:0] ky,kx;
    reg [13:0] idx;
    integer sy,sx,source_address,weight_address,output_address;
    reg padding;
    reg [17:0] weight_pointer,source_pointer;
    reg [9:0] channel_rows;
    reg [11:0] channel_kernel;
    reg [13:0] weight_offset;
    reg [17:0] weight_base;
    reg [3:0] kernel_index;
    (* max_fanout=64 *) reg [14:0] output_pointer;
    reg pad_q;
    wire word_mode = kind==2 || kind==3;     // per-lane activations
    // MAC pipeline
    reg v1,v2,v3,v4;
    reg pad2;
    reg [1:0] asel2;                         // broadcast byte within the word
    wire last_mac = ci+1 >= (kind==2 ? 1 : kind==3 ? 4 : ic) && kx+1>=kw && ky+1>=kh;
    reg signed [31:0] acc [0:3];
    reg signed [16:0] prod [0:3];
    reg signed [8:0] act_reg [0:3];
    reg signed [7:0] w_reg [0:3];
    reg signed [7:0] stage_scores [0:3];
    // Activation buffers: 4 byte lanes each, word addressed (16 KiB, 8 KiB).
    wire [31:0] aw, bw;
    reg st_we;                               // requant output store
    reg [14:0] st_addr;
    reg [7:0] st_data;
    genvar g;
    for (g=0; g<4; g=g+1) begin: abank
        (* ram_style="block" *) reg [7:0] m [0:4095];
        reg [7:0] q;
        always @(posedge clk) begin
            q <= m[source_pointer[13:2]];
            if (st_we && dst_bank==1 && st_addr[1:0]==g) m[st_addr[13:2]] <= st_data;
        end
        assign aw[g*8 +: 8] = q;
    end
    for (g=0; g<4; g=g+1) begin: bbank
        (* ram_style="block" *) reg [7:0] m [0:2047];
        reg [7:0] q;
        always @(posedge clk) begin
            q <= m[source_pointer[12:2]];
            if (st_we && dst_bank==2 && st_addr[1:0]==g) m[st_addr[12:2]] <= st_data;
        end
        assign bw[g*8 +: 8] = q;
    end
    wire [31:0] src_word = src_bank==1 ? aw : bw;
    wire [7:0] src_byte = src_bank==0 ? image_q : src_word[asel2*8 +: 8];
    wire [7:0] lane_byte [0:3];
    for (g=0; g<4; g=g+1) begin: lanes
        assign lane_byte[g] = word_mode ? src_word[g*8 +: 8] : src_byte;
    end
    // LUT ROM preserves scarce block RAM for weights and MicroBlaze memory.
    (* rom_style="distributed" *) reg [39:0] qparams [0:2739];
    reg [39:0] qp;
    reg [7:0] pixels [0:255];
    reg [7:0] pixel;
    initial begin
        $readmemh(QPARAM_FILE,qparams);
        $readmemh(PIXEL_FILE,pixels);
    end
    // Requantization pipeline A..G (one lane per cycle).
    reg [1:0] fl;                            // lane being fed in FEED
    reg vA,vB,vC,vD,vE,vF,vG;
    reg [1:0] lA,lB,lC,lD,lE,lF,lG;
    reg [5:0] scA,scB,scC,scD;
    reg [9:0] poolA,poolB,poolC,poolD,poolE;
    reg signed [33:0] p00,p01,p10,p11;
    reg signed [63:0] product,rounded;
    reg signed [31:0] high,scaled;
    reg signed [31:0] biased;
    reg [9:0] pool_round;
    reg signed [7:0] final_byte;
    reg signed [31:0] round_mask;
    wire signed [31:0] feed_acc = acc[fl];
    always @* begin
        sy = (stride==2 ? {y,1'b0} : y)+ky-pady;
        sx = (stride==2 ? {x,1'b0} : x)+kx-padx;
        padding = sy<0 || sx<0 || sy>=ih || sx>=iw;
        source_address = ((((sy << lgiw)+sx) << lgic)) + (kind==2 ? ch : ci);
        if(ic==3) source_address = ((sy << lgiw)+sx)*3+ci;
        if (kind==3) source_address = (ci << lgic)+ch;
        if (kind==4) source_address = ci;
        kernel_index = (kw==3 ? ky*3 : ky)+kx;
        // Depthwise: [position][channel], the group's 4 weights are adjacent.
        // CONV_2D/FC: lane-interleaved, 4 bytes per (position, input channel).
        if(kind==2) weight_offset=kernel_index << lgoc;
        else if(ic==3) weight_offset=(kernel_index*3+ci) << 2;
        else weight_offset=((kernel_index << lgic) | ci) << 2;
        weight_address=weight_base+weight_offset;
        output_address = (((y << lgow)+x) << lgoc)+ch;
        case (state)
            BIAS:  param_addr = bbase+(ch+0)*4;
            BWAIT: param_addr = bbase+(ch+1)*4;
            B2:    param_addr = bbase+(ch+2)*4;
            B3:    param_addr = bbase+(ch+3)*4;
            BGET:  param_addr = bbase+(ch+3)*4;
            default: param_addr = weight_pointer;
        endcase
        image_addr = layer==0 ? idx : source_pointer;
    end
    assign image_we = busy && state==PSTORE;
    assign image_data = pixel;
    assign trace_valid = busy && (st_we || state==PSTORE);
    assign trace_layer = layer;
    assign trace_addr = layer==0 ? idx : st_addr;
    assign trace_data = layer==0 ? pixel : st_data;
    // qp leads FEED by one cycle: lane 0 during DRAIN, lane fl+1 during FEED.
    wire [1:0] qlane = state==FEED ? fl+2'd1 : 2'd0;
    always @(posedge clk) qp <= qparams[qbase+ch+qlane];
    always @* begin
        st_we   = busy && vG;
        st_addr = output_pointer + lG;
        st_data = final_byte;
    end
    always @(posedge clk) begin
        done <= 0;
        // ---- MAC pipeline stages T+1 .. T+4 (ISSUE below is stage T) ----
        v1 <= 0;
        v2 <= v1; pad2 <= pad_q; asel2 <= source_pointer[1:0];
        v3 <= v2;
        if (v2) for (integer l=0; l<4; l=l+1) begin
            // same arithmetic as the single-MAC core: int8 + 128 for MEAN,
            // int8 - input zero point otherwise (both sign-extend to 9 bits)
            act_reg[l] <= kind==3 ? $signed(lane_byte[l]) + 9'sd128 : $signed(lane_byte[l]) - iz;
            w_reg[l] <= kind==3 ? 8'sd1 : (!pad2 || kind==4) ? $signed(param_q[l*8 +: 8]) : 8'sd0;
        end
        v4 <= v3;
        if (v3) for (integer l=0; l<4; l=l+1) prod[l] <= act_reg[l]*w_reg[l];
        if (v4) for (integer l=0; l<4; l=l+1) acc[l] <= acc[l]+prod[l];
        // ---- requantization pipeline ----
        vA <= busy && state==FEED; lA <= fl;
        p00 <= $signed({1'b0,feed_acc[15:0]}) * $signed({1'b0,qp[15:0]});
        p01 <= $signed({1'b0,feed_acc[15:0]}) * $signed(qp[31:16]);
        p10 <= $signed(feed_acc[31:16]) * $signed({1'b0,qp[15:0]});
        p11 <= $signed(feed_acc[31:16]) * $signed(qp[31:16]);
        scA <= -$signed(qp[39:32]);
        poolA <= feed_acc[9:0];
        // B
        vB <= vA; lB <= lA; scB <= scA; poolB <= poolA;
        product <= {{30{p00[33]}},p00} + ($signed({{30{p01[33]}},p01}) <<< 16) +
            ($signed({{30{p10[33]}},p10}) <<< 16) + ($signed({{30{p11[33]}},p11}) <<< 32);
        // C
        vC <= vB; lC <= lB; scC <= scB; poolC <= poolB;
        if(kind==2) rounded<=product+(product>=0 ? 64'sd1073741824 : -64'sd1073741823);
        else rounded<=product+(64'sd1 << (30+scB));
        // D
        vD <= vC; lD <= lC; scD <= scC; poolD <= poolC;
        if(kind==2) high<=rounded>=0 ? rounded >>> 31 : -((-rounded) >>> 31);
        else high<=rounded >>> (31+scC);
        round_mask<=(32'd1 << scC)-1;
        // E
        vE <= vD; lE <= lD; poolE <= poolD;
        if(kind==2) scaled<=(high >>> scD) +
            (((high & round_mask)>((round_mask >> 1)+(high<0 ? 32'sd1 : 32'sd0))) ? 32'sd1 : 32'sd0);
        else scaled<=high;
        // F  (MEAN uses double rounding on a proven 0..1020 sum)
        vF <= vE; lF <= lE;
        biased <= scaled+oz;
        pool_round <= poolE+10'd3;
        // G
        vG <= vF; lG <= lF;
        if(kind==3) final_byte<=pool_round[9:2]-8'd128;
        else if(biased<clo) final_byte<=clo;
        else if(biased>chi) final_byte<=chi;
        else final_byte<=biased[7:0];
        // store (st_we is vG): final layer keeps the scores
        if (busy && vG && layer==29) stage_scores[lG] <= final_byte;   // oc==4, ch==0

        if (reset) begin
            state<=IDLE; busy<=0; cycles<=0; layer<=0; idx<=0; ch<=0;
            qbase<=0; class_id<=0; output_pointer<=0;
            v2<=0; v3<=0; v4<=0;
            vA<=0; vB<=0; vC<=0; vD<=0; vE<=0; vF<=0; vG<=0;
            for (integer i=0;i<4;i=i+1) scores[i]<=0;
        end else if (abort) begin
            busy<=0; state<=IDLE;
            v2<=0; v3<=0; v4<=0;
            vA<=0; vB<=0; vC<=0; vD<=0; vE<=0; vF<=0; vG<=0;
        end else begin
            if (busy) cycles<=cycles+1;
            case(state)
                IDLE: if(start) begin busy<=1; cycles<=0; layer<=0; state<=LOAD; end
                LOAD: begin
                    `include "cnn_profile.vh"
                    state<=INIT;
                end
                INIT: begin
                    y<=0; x<=0; ch<=0; ky<=0; kx<=0; ci<=0; idx<=0;
                    state<=layer==0 ? PIXEL : BIAS;
                end
                PIXEL: state<=PWAIT;
                PWAIT: state<=PLUT;
                PLUT: begin pixel<=pixels[image_q]; state<=PSTORE; end
                PSTORE: if(idx==12287) begin layer<=1; state<=LOAD; end
                    else begin idx<=idx+1; state<=PIXEL; end
                // Bias words for lanes 0..3 arrive one cycle after their
                // address (BIAS, BWAIT, B2, B3); MEAN starts from zero.
                BIAS: begin
                    output_pointer<=output_address;
                    channel_rows<=kh==3 ? ch*3 : ch;
                    state<=BWAIT;
                end
                BWAIT: begin
                    channel_kernel<=kw==3 ? channel_rows*3 : channel_rows;
                    acc[0]<=kind==3 ? 0 : $signed(param_q);
                    state<=B2;
                end
                B2: begin acc[1]<=kind==3 ? 0 : $signed(param_q); state<=B3; end
                B3: begin acc[2]<=kind==3 ? 0 : $signed(param_q); state<=BGET; end
                BGET: begin
                    weight_base<=kind==2 ? wbase+ch : wbase+(ic==3 ? channel_kernel*3 : channel_kernel << lgic);
                    acc[3]<=kind==3 ? 0 : $signed(param_q);
                    ky<=0; kx<=0; ci<=0; state<=ISSUE;
                end
                // Pipeline stage T: one MAC (x4 lanes) per cycle until the
                // last one of this output group has been issued.
                ISSUE: begin
                    source_pointer<=padding && kind!=3 && kind!=4 ? 0 : source_address;
                    weight_pointer<=weight_address;
                    pad_q<=padding;
                    v1<=1;
                    if(ci+1 < (kind==2 ? 1 : kind==3 ? 4 : ic)) ci<=ci+1;
                    else begin
                        ci<=0;
                        if(kx+1<kw) kx<=kx+1;
                        else begin kx<=0; if(ky+1<kh) ky<=ky+1; else ky<=0; end
                    end
                    if (last_mac) state<=DRAIN;
                end
                // Leave when only the final accumulate (v4) is in flight; the
                // accumulators are complete in the next cycle.
                DRAIN: if(!v1 && !v2 && !v3) begin fl<=0; state<=FEED; end
                FEED: begin
                    fl<=fl+1;
                    if(fl==3) state<=RQWAIT;
                end
                // Leave once only the last store (vG) is left; it completes
                // this cycle, before NEXT/LOAD change ch, layer or dst_bank.
                RQWAIT: if(!vA && !vB && !vC && !vD && !vE && !vF) state<=NEXT;
                NEXT: begin
                    if(ch+4<oc) begin ch<=ch+4; state<=BIAS; end
                    else begin
                        ch<=0;
                        if(x+1<ow) begin x<=x+1; state<=BIAS; end
                        else begin x<=0;
                            if(y+1<oh) begin y<=y+1; state<=BIAS; end
                            else if(layer==29) state<=FINISH;
                            else begin layer<=layer+1; state<=LOAD; end
                        end
                    end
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
endmodule
