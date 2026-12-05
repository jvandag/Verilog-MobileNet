`timescale 1ns/1ps
module tb_wb_cnn;
    reg clk=0,reset=1,cyc=0,stb=0,we=0;
    reg [31:0] addr=0,data=0;
    reg [3:0] sel=15;
    reg px_we=0;                         // hardware image stream (odd frames)
    reg [31:0] px_word=0;
    wire ack,irq;
    wire [31:0] rd;
    always #5 clk=~clk;
    wb_cnn dut(.i_clk(clk),.i_reset(reset),.i_wb_cyc(cyc),.i_wb_stb(stb),.i_wb_we(we),
        .i_wb_addr(addr),.i_wb_data(data),.i_wb_sel(sel),.o_wb_ack(ack),.o_wb_data(rd),.o_irq(irq),
        .i_px_we(px_we),.i_px_word(px_word));
    reg [31:0] constants [0:54897];
    reg [31:0] image [0:12287];
    reg [7:0] golden [0:461059];
    reg [7:0] expect_scores [0:3];       // TFLite scores (fixtures/scores_N.mem)
    reg [7:0] pixel_lut [0:255];
    reg seen [0:461059];                 // bytes stored this frame
    integer checked=0,frame=0,count=1;
    `include "cnn_tensors.vh"
    // +RECORD: frames >= 1 write their tensor stream to fixtures/golden_N.mem
    // instead of comparing it (make the reference with the original RTL).
    integer record=0,fd=0;
    string path;
    reg [31:0] q;
    task automatic transfer(input bit write_en,input [31:0] a,d,output [31:0] r);
        integer timeout;
        begin
            @(negedge clk); cyc=1; stb=1; we=write_en; addr=32'h80050000+a; data=d;
            @(negedge clk); stb=0; timeout=0;
            while(!ack) begin @(negedge clk); timeout=timeout+1; if(timeout>12) $fatal(1,"Wishbone timeout %h",a); end
            r=rd;
            @(negedge clk); cyc=0; we=0;
            @(negedge clk);
        end
    endtask
    task automatic wr(input [31:0] a,d);
        reg [31:0] unused;
        transfer(1,a,d,unused);
    endtask
    // Every byte the core stores (8 slots x 2 lane halves per clock), checked
    // at its NHWC position in the flat tensor stream.  Layer 0 (QUANTIZE) is
    // folded into the first CONV_2D's reads, so its 49,152 bytes are never
    // stored; frames are complete when every other byte was stored once.
    always @(posedge clk) if(dut.core.st_v) begin
        for(integer s=0;s<8;s=s+1) if(dut.core.st_mask[s])
            for(integer h=0;h<2;h=h+1) if(h==0 || dut.core.lanes16) begin
                integer a;
                reg [7:0] v;
                a = TENSOR_BASE[dut.core.layer] + (dut.core.r_n0[13]+s)*dut.core.oc
                    + dut.core.r_ch[13] + h*8 + dut.core.r_l[13];
                v = dut.core.fb[s][h];
                if(a<49152 || a>=TENSOR_BYTES || (dut.core.layer<29 && a>=TENSOR_BASE[dut.core.layer+1]))
                    $fatal(1,"frame=%0d layer=%0d slot %0d: store outside the layer (flat=%0d)",frame,dut.core.layer,s,a);
                if(seen[a]) $fatal(1,"frame=%0d layer=%0d: byte stored twice (flat=%0d)",frame,dut.core.layer,a);
                seen[a]=1;
                if(fd!=0) golden[a]=v;
                else if(v !== golden[a])
                    $fatal(1,"frame=%0d layer=%0d pixel=%0d ch=%0d expected=%h actual=%h flat=%0d",
                        frame,dut.core.layer,(a-TENSOR_BASE[dut.core.layer])/dut.core.oc,
                        (a-TENSOR_BASE[dut.core.layer])%dut.core.oc,golden[a],v,a);
                checked=checked+1;
            end
    end
    initial begin
        if(!$value$plusargs("FRAMES%d",count) && !$value$plusargs("COUNT=%d",count)) begin
            integer count_file;
            count_file=$fopen("fixtures/count.txt","r");
            if(count_file) begin
                if($fscanf(count_file,"%d",count)!=1) $fatal(1,"invalid fixture count");
                $fclose(count_file);
            end
        end
        if($test$plusargs("RECORD")) record=1;
        $readmemh("fixtures/constants.mem",constants);
        $readmemh("pixels.mem",pixel_lut);
        repeat(8) @(negedge clk); reset=0;
        transfer(0,0,0,q); if(q!==32'h434e4e34) $fatal(1,"ID %h",q);
        wr(4096,32'h12345678);
        sel=5; wr(4096,32'haabbccdd); sel=15;
        transfer(0,4096,0,q); if(q!==32'h12bb56dd) $fatal(1,"SEL %h",q);
        // A captured request cancelled before execution must not write or ACK.
        @(negedge clk); cyc=1; stb=1; we=1; addr=32'h80051000; data=0;
        @(negedge clk); cyc=0; stb=0;
        repeat(4) begin @(negedge clk); if(ack) $fatal(1,"cancelled ACK"); end
        transfer(0,4096,0,q); if(q!==32'h12bb56dd) $fatal(1,"cancelled write");
        transfer(0,8,0,q); if(!q[3]) $fatal(1,"built-in MODEL_VALID");
        wr(4,1); transfer(0,28,0,q); if(q!=5) $fatal(1,"START without complete image"); wr(16,3);
        wr(48,0);
        wr(52,0); transfer(0,28,0,q); if(q!=7) $fatal(1,"ROM write protection"); wr(16,3);
        wr(48,0);
        for(integer i=0;i<54898;i=i+1) begin
            transfer(0,52,0,q); if(q!==constants[i]) $fatal(1,"constant readback %0d %h",i,q);
        end
        wr(4,4); transfer(0,8,0,q); if(q[3]!==1) $fatal(1,"commit %h",q);
        wr(12,3);
        for(frame=0;frame<count;frame=frame+1) begin
            path=$sformatf("fixtures/image_%0d.mem",frame); $readmemh(path,image);
            path=$sformatf("fixtures/golden_%0d.mem",frame);
            if(record && frame>0) begin fd=$fopen(path,"w"); if(fd==0) $fatal(1,"cannot write %s",path); end
            else $readmemh(path,golden);
            for(integer i=0;i<TENSOR_BYTES;i=i+1) seen[i]=0;
            path=$sformatf("fixtures/scores_%0d.mem",frame); $readmemh(path,expect_scores);
            checked=0;
            if(frame%2) begin
                // Odd frames: load through the stream port (one word every 8 clocks)
                for(integer i=0;i<12288;i=i+1) begin
                    @(negedge clk); px_we=1; px_word=image[i];
                    @(negedge clk); px_we=0;
                    repeat(6) @(negedge clk);
                end
                repeat(4) @(negedge clk);
            end else
                for(integer i=0;i<12288;i=i+1) wr(4096+i*4,image[i]);
            wr(4,1);
            if(frame==0) begin
                // A stream word while busy is dropped (else the next START fails).
                @(negedge clk); px_we=1; px_word=32'hdeadbeef;
                @(negedge clk); px_we=0;
                // Protected write must ACK promptly without damaging inference.
                wr(4096,0); transfer(0,28,0,q); if(q!=3) $fatal(1,"busy write");
                wr(16,2);
            end
            wait(irq);
            transfer(0,8,0,q); if(q[2:0]!==2) $fatal(1,"completion status %h",q);
            for(integer i=0;i<4;i=i+1) begin
                transfer(0,256+i*4,0,q);
                if($signed(q)!=$signed(expect_scores[i]))
                    $fatal(1,"frame %0d score %0d: %0d, TFLite %0d",frame,i,$signed(q[7:0]),$signed(expect_scores[i]));
            end
            if(fd!=0) begin
                // layer 0 = the image through the pixel LUT, then the stores
                for(integer i=0;i<49152;i=i+1) $fwrite(fd,"%02x\n",pixel_lut[image[i/4][(i%4)*8 +: 8]]);
                for(integer i=49152;i<TENSOR_BYTES;i=i+1) $fwrite(fd,"%02x\n",golden[i]);
                $fclose(fd); fd=0;
            end
            if(checked != TENSOR_BYTES-49152) $fatal(1,"stored %0d bytes, expected %0d",checked,TENSOR_BYTES-49152);
            $display("FRAME %0d PASS: %0d tensor bytes %s, %0d cycles",frame,checked,
                (record && frame>0) ? "recorded" : "match",dut.cycles);
            wr(16,3); if(irq) $fatal(1,"IRQ W1C");
        end
        $display("TEST PASSED"); $finish;
    end
    initial begin #2000000000; $fatal(1,"global timeout"); end
endmodule
