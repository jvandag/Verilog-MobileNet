// Synchronous dual-port word RAM: host word port (read/write, 1-clock read)
// and an engine read port (2-clock read: BRAM, then its output register).
// wb_cnn hands the host port to the engine while busy (layer 0 writes the
// preprocessed image back through it).
module cnn_ram #(parameter WORDS=3072)(
    input wire clk,
    input wire host_en, input wire [3:0] host_we,
    input wire [17:0] host_addr, input wire [31:0] host_data,
    output reg [31:0] host_q,
    input wire [17:0] core_addr,     // byte address; word = core_addr >> 2
    output reg [31:0] core_q
);
    (* ram_style="block" *) reg [31:0] mem [0:WORDS-1];
    reg [31:0] core_d;
    always @(posedge clk) begin
        if(host_en) begin
            host_q <= mem[host_addr >> 2];
            for(integer b=0;b<4;b=b+1)
                if(host_we[b]) mem[host_addr >> 2][b*8 +: 8] <= host_data[b*8 +: 8];
        end
    end
    always @(posedge clk) begin
        core_d <= mem[core_addr >> 2];
        core_q <= core_d;
    end
endmodule
