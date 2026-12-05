// Immutable, initialized weight/bias ROM. No flip-flop weight bank.
// One 128-bit read port (two consecutive 64-bit words from any 8-byte
// aligned address), shared by the engine and (while idle) host readback.
// The 64-bit words alternate between two sets of 27 banks, E (even word
// index) and O (odd), so the two words always come from different banks.
// Read latency 5 clocks: addr is sampled on edge 0 and q holds
// {word w+1, word w} (w = addr[17:3]) after edge 4 (E/O addresses, BRAM,
// BRAM output register, then a two-stage pipelined 27-bank mux per set:
// 8:1 within groups of 8 banks, then 4:1 and the E/O swap).
module cnn_weights(
    input wire clk,
    input wire [17:0] addr,          // byte address; bits [2:0] ignored
    output reg [127:0] q
);
`ifdef CNN_FAST_SIM
    // Cycle-equivalent model for long image regressions. The separate primitive
    // ROM test checks every word of the real banks before using this.
    reg [31:0] words32 [0:54899];
    reg [127:0] d0,d1,d2,d3;
    integer i;
    initial begin
        words32[54898]=0; words32[54899]=0;
        $readmemh("weights.mem",words32,0,54897);
    end
    always @(posedge clk) begin
        i = {addr[17:3],1'b0};
        d0<={words32[i+3],words32[i+2],words32[i+1],words32[i]};
        d1<=d0; d2<=d1; d3<=d2; q<=d3;
    end
`else
    wire [63:0] ewords [0:26], owords [0:26];
    // word index within E / O (stage 0); each bit drives 27 BRAM address
    // pins spread over the ROM's columns, so let synthesis replicate it
    (* max_fanout = 8 *) reg [13:0] ea,oa;
    reg [4:0] eb1,ob1;               // bank of the word in the BRAM latch
    // bank of the word in the output registers: one copy per mux group, as
    // each drives 64 8:1 muxes spread over that group's BRAM columns
    (* max_fanout = 32 *) reg [2:0] eb2 [0:3], ob2 [0:3];
    (* max_fanout = 32 *) reg [1:0] eg2,og2,eg3,og3;
    reg [63:0] egrp [0:3], ogrp [0:3];
    reg sw1,sw2,sw3,sw4;             // w odd: word w is in O, word w+1 in E
    `include "cnn_weight_banks.vh"
    always @(posedge clk) begin
        oa<=addr[17:4]; ea<=addr[17:4]+addr[3]; sw1<=addr[3];
        eb1<=ea[13:9]; ob1<=oa[13:9]; sw2<=sw1;
        for(integer g=0;g<4;g=g+1) begin eb2[g]<=eb1[2:0]; ob2[g]<=ob1[2:0]; end
        eg2<=eb1[4:3]; og2<=ob1[4:3]; sw3<=sw2;
        for(integer g=0;g<4;g=g+1) begin
            egrp[g]<=ewords[g*8+(g==3 && eb2[g]>2 ? 2 : eb2[g])];
            ogrp[g]<=owords[g*8+(g==3 && ob2[g]>2 ? 2 : ob2[g])];
        end
        eg3<=eg2; og3<=og2; sw4<=sw3;
        q<=sw4 ? {egrp[eg3],ogrp[og3]} : {ogrp[og3],egrp[eg3]};
    end
`endif
endmodule
