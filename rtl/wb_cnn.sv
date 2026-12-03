// Wishbone slave at region 5. Byte offsets follow docs/hardware-plan.md.
// Weights and configuration are compiled into ROM; writes are rejected.
// Load raw RGB in ascending, full-word order before START. No model load is needed.
// i_px_we/i_px_word: the same load from a hardware stream (the ESP32 link's
// downscaler): each word goes to the next image address, exactly as an
// ascending host write would, so START's 49,152-byte check covers it too.
// Words arriving while busy or after a full image are dropped.
// While busy the engine owns the weight ROM's read port and the image RAM's
// host port (layer 0 writes the preprocessed image back through it).
// PARAM_DATA reads wait for the ROM's 4-clock latency (about 8 clocks per
// access in all).
module wb_cnn #(
    parameter QPARAM_FILE="qparams.mem", BIAS_FILE="biases.mem", PIXEL_FILE="pixels.mem"
)(
    input wire i_clk,i_reset,i_wb_cyc,i_wb_stb,i_wb_we,
    input wire [31:0] i_wb_addr,i_wb_data,
    input wire [3:0] i_wb_sel,
    output reg o_wb_ack, output reg [31:0] o_wb_data,
    output wire o_irq,
    input wire i_px_we, input wire [31:0] i_px_word
);
    reg [1:0] phase;
    reg [15:0] addr;
    reg [31:0] data,pa;
    reg [3:0] sel;
    reg we;
    reg read_image,read_param;
    reg model_valid,start,abort;
    reg [1:0] irq_enable,irq_status;
    reg [31:0] error_code;
    // next IMAGE byte offset expected (0x1000 = none loaded, 0xD000 = complete);
    // kept in address form so a write only needs an equality compare
    reg [15:0] img_next;
    wire busy,done;
    wire [31:0] cycles;
    wire [1:0] class_id;
    wire signed [7:0] scores [0:3];
    wire [17:0] ia,ca,iwa;
    wire iw;
    wire [31:0] iwd,iq,host_image;
    wire [63:0] cq;
    reg [17:0] rom_haddr;            // host readback address (while idle)
    reg [2:0] rom_wait;
    reg rom_half;
    wire [31:0] host_param = rom_half ? cq[63:32] : cq[31:0];
    wire execute = phase==1 && i_wb_cyc;
    wire image_access = addr>=16'h1000 && addr<16'hd000;
    wire param_access = addr==16'h34 && pa<219592 && pa[1:0]==0;
    wire image_host_en = execute && image_access && !busy && !i_reset && addr[1:0]==0;
    // Stream words wait out a host access cycle (phase 1), which can also
    // change img_next.
    reg px_pend;
    reg [31:0] px_data;
    wire px_go = px_pend && phase!=1 && !busy && img_next!=16'hd000;
    wire [17:0] px_addr = {2'b0,img_next}-18'h1000;
    cnn_ram #(.WORDS(12288)) image_ram (
        .clk(i_clk),.host_en(busy ? iw : image_host_en || px_go),
        .host_we(busy ? {4{iw}} : px_go ? 4'hf : we ? sel : 4'b0),
        .host_addr(busy ? iwa : px_go ? px_addr : {2'b0,addr}-18'h1000),
        .host_data(busy ? iwd : px_go ? px_data : data),.host_q(host_image),
        .core_addr(ia),.core_q(iq));
    cnn_weights parameter_rom (.clk(i_clk),.addr(busy ? ca : rom_haddr),.q(cq));
    cnn_core #(.QPARAM_FILE(QPARAM_FILE),.BIAS_FILE(BIAS_FILE),.PIXEL_FILE(PIXEL_FILE)) core (
        .clk(i_clk),.reset(i_reset),.start(start),.abort(abort),.busy(busy),.done(done),
        .cycles(cycles),.class_id(class_id),.scores(scores),
        .image_addr(ia),.image_q(iq),.image_we(iw),.image_waddr(iwa),.image_wdata(iwd),
        .param_addr(ca),.param_q(cq),
        .trace_valid(),.trace_layer(),.trace_addr(),.trace_bytes(),.trace_data());
    assign o_irq = |(irq_enable & irq_status);
    task automatic fault(input [31:0] code);
        begin error_code<=code; irq_status[1]<=1; end
    endtask
    always @(posedge i_clk) begin
        o_wb_ack<=0; start<=0; abort<=0;
        if(i_reset) begin
            phase<=0; o_wb_data<=0; model_valid<=1; irq_enable<=0; irq_status<=0;
            error_code<=0; pa<=0; img_next<=16'h1000; px_pend<=0; rom_wait<=0;
        end else begin
            if(i_px_we) begin px_pend<=1; px_data<=i_px_word; end
            else if(px_pend && phase!=1) px_pend<=0;
            if(px_go) img_next<=img_next+4;
            if(!i_wb_cyc) phase<=0;
            else case(phase)
                0: if(i_wb_stb) begin addr<=i_wb_addr[15:0]; data<=i_wb_data; sel<=i_wb_sel; we<=i_wb_we; phase<=1; end
                1: begin
                    phase<=2;
                    read_image<=image_access && !busy;
                    read_param<=param_access && !busy;
                    // ROM readback: address now, data 4 clocks later
                    rom_haddr<=pa[17:0]; rom_half<=pa[2];
                    rom_wait<=(!we && param_access && !busy) ? 3'd4 : 3'd0;
                    if(!we && param_access && busy) fault(3);
                    if(addr[1:0]!=0) fault(1);
                    else if(image_access) begin
                        if(busy) fault(3);
                        else if(we) begin
                            if(addr==img_next && sel==15) img_next<=img_next+4;
                            else img_next<=16'h1000;
                        end
                    end else if(we && sel!=0) case(addr)
                        16'h04: if(!sel[0]) begin end
                            else if(data==2) begin abort<=1; irq_status[0]<=0; img_next<=16'h1000; end
                            else if(busy || start) fault(3);
                            else if(data==4) model_valid<=1; // built-in profile is already committed
                            else if(data==1) begin
                                if(!model_valid) fault(4);
                                else if(irq_status!=0 || img_next!=16'hd000) fault(5);
                                else begin start<=1; img_next<=16'h1000; end
                            end else fault(2);
                        16'h0c: if(sel[0]) irq_enable<=data[1:0];
                        16'h10: if(sel[0]) begin
                            irq_status<=irq_status & ~data[1:0];
                            if(data[1]) error_code<=0;
                        end
                        16'h30: begin
                            for(integer b=0;b<4;b=b+1) if(sel[b]) pa[b*8 +: 8]<=data[b*8 +: 8];
                        end
                        16'h34: fault(7); // immutable model ROM
                        default: fault(1);
                    endcase
                    else if(!we && !(image_access || param_access || addr==0 || addr==8 || addr==12 || addr==16 ||
                        addr==20 || addr==24 || addr==28 || addr==32 || addr==36 || addr==40 || addr==44 || addr==48 ||
                        (addr>=256 && addr<=268))) fault(1);
                    if(!we && param_access && !busy) pa<=pa+4;
                end
                2: if(rom_wait!=0) rom_wait<=rom_wait-1;
                else begin
                    phase<=3; o_wb_ack<=1; o_wb_data<=0;
                    if(!we && addr[1:0]==0) begin
                        if(read_image) o_wb_data<=host_image;
                        else if(read_param) o_wb_data<=host_param;
                        else case(addr)
                            0: o_wb_data<=32'h434e4e34;
                            8: o_wb_data<={28'b0,model_valid,irq_status[1],irq_status[0],busy};
                            12: o_wb_data<={30'b0,irq_enable};
                            16: o_wb_data<={30'b0,irq_status};
                            20: o_wb_data<={30'b0,class_id};
                            24: o_wb_data<=cycles;
                            28: o_wb_data<=error_code;
                            32: o_wb_data<=219592;
                            36: o_wb_data<=49152;
                            40: o_wb_data<=4;
                            44: o_wb_data<=0; // configuration is fixed in this bitstream
                            48: o_wb_data<=pa;
                            256,260,264,268: o_wb_data<={{24{scores[(addr-256)>>2][7]}},scores[(addr-256)>>2]};
                            default: o_wb_data<=0;
                        endcase
                    end
                end
                3: if(!i_wb_stb) phase<=0;
            endcase
            // New completion wins over W1C on this edge.
            if(done) irq_status[0]<=1;
        end
    end
endmodule
