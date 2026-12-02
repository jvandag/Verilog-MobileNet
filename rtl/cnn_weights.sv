// Immutable, initialized weight/bias ROM. No flip-flop weight bank.
// One 64-bit read port, shared by the engine and (while idle) host readback.
// Read latency 4 clocks: addr is sampled on edge 0 and q holds that word
// after edge 3 (BRAM, BRAM output register, then a two-stage pipelined
// 54-bank mux: 8:1 within groups of 8 banks, then 7:1).
module cnn_weights(
    input wire clk,
    input wire [17:0] addr,          // byte address; bits [2:0] ignored
    output reg [63:0] q
);
`ifdef CNN_FAST_SIM
    // Cycle-equivalent model for long image regressions. The separate primitive
    // ROM test checks every word of the real banks before using this.
    reg [31:0] words32 [0:54897];
    reg [63:0] d1,d2,d3;
    initial $readmemh("weights.mem",words32);
    always @(posedge clk) begin
        d1<={words32[{addr[17:3],1'b1}],words32[{addr[17:3],1'b0}]};
        d2<=d1; d3<=d2; q<=d3;
    end
`else
    wire [63:0] words [0:53];
    reg [5:0] bank1;                 // bank of the word in the BRAM latch
    // bank of the word in the output registers: one copy per mux group, as
    // each drives 64 8:1 muxes spread over that group's BRAM columns
    (* max_fanout = 32 *) reg [2:0] bank2 [0:6];
    (* max_fanout = 32 *) reg [2:0] group2,group3;
    reg [63:0] grp [0:6];
    `include "cnn_weight_banks.vh"
    always @(posedge clk) begin
        bank1<=addr[17:12];
        for(integer g=0;g<7;g=g+1) bank2[g]<=bank1[2:0];
        group2<=bank1[5:3];
        for(integer g=0;g<7;g=g+1)
            grp[g]<=words[g*8+(g==6 && bank2[g]>5 ? 5 : bank2[g])];
        group3<=group2;
        q<=grp[group3];
    end
`endif
endmodule
