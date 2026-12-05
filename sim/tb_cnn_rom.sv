`timescale 1ns/1ps
// Physical ROM test: every 64-bit word of the 54 RAMB36E1 banks through the
// single 128-bit read port (5-clock latency), in an order that switches bank
// and mux group on every read, at even and odd word addresses (the E/O swap),
// then a held address.
module tb_cnn_rom;
    reg clk=0;
    reg [17:0] a=0;
    wire [127:0] q;
    reg [31:0] expected [0:54897];
    reg [17:0] pipe [1:5];
    integer n=0;
    always #5 clk=~clk;
    cnn_weights dut(.clk(clk),.addr(a),.q(q));
    function automatic [31:0] w32(input integer i);
        w32 = i<=54897 ? expected[i] : 32'h0;
    endfunction
    function automatic [127:0] word(input [17:0] byte_addr);
        integer i;
        begin
            i=(byte_addr>>3)*2;
            word={w32(i+3),w32(i+2),w32(i+1),w32(i)};
        end
    endfunction
    always @(posedge clk) begin
        pipe[1]<=a; pipe[2]<=pipe[1]; pipe[3]<=pipe[2]; pipe[4]<=pipe[3]; pipe[5]<=pipe[4];
    end
    initial begin
        $readmemh("weights.mem",expected);
        repeat(20) @(negedge clk);
        // 27,449 words; even then odd word indices from the two ends
        for(integer i=0;i<27449+5;i=i+1) begin
            if(i<27449) a=((i%2) ? 27448-(i>>1) : (i>>1))*8;
            @(posedge clk); #1;
            if(i>=5) begin
                if(q!==word(pipe[5])) $fatal(1,"physical ROM word at byte %0d: %h, expected %h",pipe[5],q,word(pipe[5]));
                n=n+1;
            end
        end
        a=8*1234;
        repeat(8) @(posedge clk); #1;
        if(q!==word(a)) $fatal(1,"held address");
        $display("ROM TEST PASSED: %0d 64-bit words through the read port",n); $finish;
    end
    initial begin #10000000; $fatal(1,"ROM timeout"); end
endmodule
