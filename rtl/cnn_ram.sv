// Image RAM: 12288 32-bit words (49,152 bytes of raw RGB) in 8 banks
// interleaved by word: word w is row w/8 of bank w%8.  Each bank is true
// dual port.
//   - Idle: port A is the host word port (read/write, 1-clock read).
//   - Busy: the engine owns both ports of every bank (2-clock reads: BRAM,
//     then a register), so it can read 16 consecutive words per clock: the
//     first CONV_2D's window for 8 output pixels.  The engine never writes.
module cnn_ram (
    input wire clk, busy,
    input wire host_en, input wire [3:0] host_we,
    input wire [17:0] host_addr, input wire [31:0] host_data,   // byte address
    output wire [31:0] host_q,
    input wire [7:0][10:0] core_a_addr, core_b_addr,            // row per bank
    output reg [7:0][31:0] core_a_q, core_b_q
);
    wire [31:0] qa_all [0:7];
    reg [2:0] host_bank;
    always @(posedge clk) if(host_en) host_bank <= host_addr[4:2];
    assign host_q = qa_all[host_bank];
    for(genvar b=0;b<8;b=b+1) begin : bank
        (* ram_style="block" *) reg [31:0] mem [0:1535];
        reg [31:0] qa,qb;
        wire hsel = host_en && host_addr[4:2]==b;
        wire [10:0] aa = busy ? core_a_addr[b] : host_addr[15:5];
        always @(posedge clk) begin
            if(busy || hsel) begin
                qa <= mem[aa];
                for(integer k=0;k<4;k=k+1)
                    if(!busy && host_we[k]) mem[aa][k*8 +: 8] <= host_data[k*8 +: 8];
            end
        end
        always @(posedge clk) qb <= mem[core_b_addr[b]];
        always @(posedge clk) begin core_a_q[b] <= qa; core_b_q[b] <= qb; end
        assign qa_all[b] = qa;
    end
endmodule
