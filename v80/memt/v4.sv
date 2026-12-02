module v4(input logic clk, input logic en, input logic [3:0] a, input logic [7:0] d, input logic [7:0] bwen, output logic [7:0] q);
  reg [7:0] m [15:0]; reg [7:0] t;
  always @(posedge clk) begin
    if (en) begin
      t = m[a];
      t = (t & bwen) | (d & ~bwen);
      m[a] = t;
    end
  end
  assign q = m[a];
endmodule
