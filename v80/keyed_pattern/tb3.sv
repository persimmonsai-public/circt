module tb3; logic [7:0] o0,o1,o2,o3,o4,o6,o7,o9,o10; logic [15:0] o5; logic [3:0] o8; logic [11:0] o11; kp3 t(.*);
  initial begin #1 $display("RES %h %h %h %h %h %h %h %h %h %h %h %h", o0,o1,o2,o3,o4,o5,o6,o7,o8,o9,o10,o11); end endmodule
