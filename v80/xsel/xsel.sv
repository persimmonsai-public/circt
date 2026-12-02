// IEEE 1800 11.5.1: a procedural write through a packed bit / part-select
// whose index has an x or z bit writes nothing.
module xsel (
  input  logic        clk,
  input  logic        rst_ni,
  input  logic [2:0]  x_sel,
  input  logic        d,
  input  logic [1:0]  x_isel,
  input  logic [3:0]  dv,
  input  logic [7:0]  base,
  output logic [7:0]  q,
  output logic [7:0]  c,
  output logic [15:0] w,
  output logic [7:0]  demux
);
  // stream_demux shape
  always_comb begin
    demux = '0;
    demux[x_sel] = d;
  end
  always_comb begin
    c = base;
    c[x_sel] = d;
  end
  always_comb begin
    w = {base, base};
    w[x_isel*4 +: 4] = dv;
  end
  always_ff @(posedge clk or negedge rst_ni)
    if (!rst_ni) q <= '0;
    else q[x_sel] <= d;
endmodule
