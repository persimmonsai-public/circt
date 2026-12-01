// Regression: index-keyed assignment patterns on fixed arrays (slang forFixedArray element order).
module kp3_sub #(parameter bit [3:0][1:0] C = '0) (output logic [3:0] o);
  for (genvar i = 0; i < 4; i++) begin : g
    if (C[i][0]) begin : gen_connection
      assign o[i] = 1'b1;
    end else begin : gen_no_connection
      assign o[i] = 1'b0;
    end
  end
endmodule
module kp3(output logic [7:0] o0, output logic [7:0] o1, output logic [7:0] o2, output logic [7:0] o3,
           output logic [7:0] o4, output logic [15:0] o5, output logic [7:0] o6, output logic [7:0] o7,
           output logic [3:0] o8, output logic [7:0] o9, output logic [7:0] o10, output logic [11:0] o11);
  localparam bit [3:0][1:0] Desc  = '{3: 2'b01, 0: 2'b10, default: 2'b00};
  localparam bit [0:3][1:0] Asc   = '{0: 2'b01, 3: 2'b10, default: 2'b00};
  localparam bit [3:0][1:0] Mixed = '{1: 2'b11, 3: 2'b01, 2: 2'b10, 0: 2'b00};          // keys out of order
  localparam bit [3:0][1:0] Dflt  = '{2: 2'b01, default: 2'b11};
  localparam bit [4:1][1:0] Off   = '{4: 2'b01, 1: 2'b10, default: 2'b00};              // non-zero based, descending
  localparam bit [1:0][1:0][3:0] Nest = '{1: '{1: 4'h1, 0: 4'h2}, 0: '{1: 4'h3, 0: 4'h4}};  // nested packed
  localparam bit [1:0] UnD [3:0] = '{3: 2'b01, 0: 2'b10, default: 2'b00};              // unpacked descending
  localparam bit [1:0] UnA [0:3] = '{3: 2'b01, 0: 2'b10, default: 2'b00};              // unpacked ascending
  localparam bit [3:0][1:0] Conn = '{3: 2'b01, 2: 2'b00, 1: 2'b01, 0: 2'b00};           // as an axi_xbar Connectivity row set
  localparam bit [3:0][1:0] Rep  = '{2{2'b01, 2'b10}};                                  // replicated (positional)
  localparam bit [3:0][1:0] Typ  = '{int: 1, default: 2'b10};                           // type key
  localparam bit [2:0][3:0] Wide = '{2: 4'ha, 1: 4'hb, 0: 4'hc};
  assign o0 = Desc; assign o1 = Asc; assign o2 = Mixed; assign o3 = Dflt; assign o4 = Off; assign o5 = Nest;
  assign o6 = {UnD[3], UnD[2], UnD[1], UnD[0]}; assign o7 = {UnA[3], UnA[2], UnA[1], UnA[0]};
  kp3_sub #(.C(Conn)) u (.o(o8));
  assign o9 = Rep; assign o10 = Typ; assign o11 = Wide;
endmodule
