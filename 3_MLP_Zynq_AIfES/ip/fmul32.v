// ============================================================================
// fmul32.v - IEEE-754 single-precision (float32) multiplier, 2-stage pipeline
//
//   y = a * b, round to nearest, ties to even (same rounding as the ARM FPU)
//
//   - Denormal inputs are treated as zero and results smaller than the
//     smallest normal number (2^-126) are flushed to zero (DAZ / FTZ).
//     For every product in the normal range the result is bit-exact with
//     the IEEE-754 multiplication done by the Cortex-A9.
//   - 0 * x = signed 0, inf * x = signed inf, NaN or inf * 0 = NaN (0x7FC00000),
//     overflow = signed inf.
//
//   Pipeline:  stage 1 (start)  : decode, 24x24-bit mantissa product, exponent sum
//              stage 2 (+1 clk) : normalisation, rounding, special cases -> y
//   'done' is high one clock after the result is written in y.
// ============================================================================
`timescale 1ns / 1ps

module fmul32 (
    input  wire        clk,
    input  wire        resetn,
    input  wire        start,     // a and b are valid on this clock edge
    input  wire [31:0] a,
    input  wire [31:0] b,
    output reg  [31:0] y,
    output reg         done
);

    // ---------------------------------------------------------------- decode
    wire        sa = a[31],     sb = b[31];
    wire [7:0]  ea = a[30:23],  eb = b[30:23];
    wire [22:0] fa = a[22:0],   fb = b[22:0];

    wire a_zero = (ea == 8'd0);                     // zero or denormal (DAZ)
    wire b_zero = (eb == 8'd0);
    wire a_inf  = (ea == 8'hFF) && (fa == 23'd0);
    wire b_inf  = (eb == 8'hFF) && (fb == 23'd0);
    wire a_nan  = (ea == 8'hFF) && (fa != 23'd0);
    wire b_nan  = (eb == 8'hFF) && (fb != 23'd0);

    // ---------------------------------------------------------------- stage 1
    reg               s1_valid;
    reg               s1_sign;
    reg signed  [9:0] s1_exp;      // ea + eb - 127, range [-125, 381]
    reg        [47:0] s1_prod;     // 1.fa * 1.fb, in [1, 4)
    reg               s1_nan, s1_inf, s1_zero;

    always @(posedge clk) begin
        if (!resetn) begin
            s1_valid <= 1'b0;
        end else begin
            s1_valid <= start;
            if (start) begin
                s1_sign <= sa ^ sb;
                s1_exp  <= $signed({2'b00, ea}) + $signed({2'b00, eb}) - 10'sd127;
                s1_prod <= {1'b1, fa} * {1'b1, fb};
                s1_nan  <= a_nan | b_nan | (a_inf & b_zero) | (b_inf & a_zero);
                s1_inf  <= a_inf | b_inf;
                s1_zero <= a_zero | b_zero;
            end
        end
    end

    // ------------------------------------------------- normalise and round
    wire              hi     = s1_prod[47];                          // product >= 2
    wire       [22:0] mant   = hi ? s1_prod[46:24] : s1_prod[45:23];
    wire              guard  = hi ? s1_prod[23]    : s1_prod[22];
    wire              sticky = hi ? |s1_prod[22:0] : |s1_prod[21:0];
    wire signed [9:0] exp_n  = s1_exp + (hi ? 10'sd1 : 10'sd0);

    wire              rnd    = guard & (sticky | mant[0]);            // ties to even
    wire       [23:0] mant_r = {1'b0, mant} + {23'd0, rnd};
    wire       [22:0] mant_f = mant_r[23] ? 23'd0 : mant_r[22:0];     // 1.111..1 + 1 = 10.0
    wire signed [9:0] exp_f  = exp_n + (mant_r[23] ? 10'sd1 : 10'sd0);

    // ---------------------------------------------------------------- stage 2
    always @(posedge clk) begin
        if (!resetn) begin
            y    <= 32'd0;
            done <= 1'b0;
        end else begin
            done <= s1_valid;
            if (s1_valid) begin
                if (s1_nan)                     y <= 32'h7FC00000;                 // NaN
                else if (s1_inf)                y <= {s1_sign, 8'hFF, 23'd0};      // inf
                else if (s1_zero)               y <= {s1_sign, 31'd0};             // 0
                else if (exp_f >= 10'sd255)     y <= {s1_sign, 8'hFF, 23'd0};      // overflow
                else if (exp_f <= 10'sd0)       y <= {s1_sign, 31'd0};             // underflow (FTZ)
                else                            y <= {s1_sign, exp_f[7:0], mant_f};
            end
        end
    end

endmodule
