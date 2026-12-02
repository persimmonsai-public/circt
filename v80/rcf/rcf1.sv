// RemoveControlFlow regression: in_valid must not depend on in_ready (the branch after its assignment)
module rcf1 (input logic [1:0] st, input logic vin, input logic full, input logic rdy, input logic rspv,
             output logic [1:0] st_d, output logic in_valid, output logic rdy_o, output logic pop);
  always_comb begin
    st_d = st; rdy_o = 1'b0; pop = 1'b0; in_valid = 1'b0;
    unique case (st)
      2'd0: if (vin) st_d = 2'd1;
      2'd1: begin if (!full) begin in_valid = 1'b1; if (rdy) st_d = 2'd2; end end
      2'd2: if (rspv) begin pop = 1'b1; st_d = 2'd3; end
      2'd3: begin st_d = 2'd0; rdy_o = 1'b1; end
      default: ;
    endcase
  end
endmodule
