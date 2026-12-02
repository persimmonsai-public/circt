module v2(input logic clk, input logic en, input logic wen, input logic [3:0] a, input logic [7:0] d, output logic [7:0] q);
  reg [7:0] m [15:0];
  always @(posedge clk) begin
    if (en && !wen) m[a] = d;
  end
  assign q = m[a];
endmodule
