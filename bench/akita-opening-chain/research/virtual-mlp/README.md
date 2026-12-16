# Registered units for the virtual MLP

Use [I0443](../../../../research/intents/I0443-virtual-swiglu.md) and the [local BF16 model](../digit-budget/README.md). Set ROOT to the Qwen3-0.6B snapshot c1899de289a04d12100db370d81485cdf75e47ca. Both Python programs read the original checkpoint with NumPy. Run from this directory with an existing output folder.

```sh
out=../../results/virtual-mlp
python3 -B certify.py "$ROOT" "$out"
python3 -B diagonal.py "$ROOT" "$out"
```

[Plain scaling](certify.py) loads the BF16 bits directly, multiplies the post-attention normalization gain into each of Gate and Up and applies floor(x+1/2) on the desired grid. Gate and Up widths are total dot fractional bits. The stored weights have that many fractional bits minus the normalized activation width h. Down and SiLU label widths are direct. In gate.csv, unit_rms is the hypothetical standard deviation of uniform rounding noise on a single component. Relative errors are Frobenius norms of differences divided by the original folded matrix norm.

[Diagonal scaling](diagonal.py) uses the smallest nonnegative binary exponent needed to keep each column within int16. Apply the larger of the two exponents before rounding the normalized input, capped at 9−h. Keep any additional exponent at the corresponding projection. Quantize the floating weights directly after choosing the grid. The certificate multiplies the int16 codes by their full scale. For H divided by the pre-scale the row radius is still L. Clear the common denominator of this rational vector before Cauchy and divide afterwards. The dot result is integral because each effective column contains its pre-scale. An upper bound strictly below m+1 then implies an integer absolute bound m. The envelope is the maximum over output columns of the sum of absolute Down weights times those Up bounds. Divide 2⁶² by it, round down and express that allowable activation in real units.

The 'before' counts use absolute values above 32767. The signed packing test itself permits −32768. Digests concatenate little-endian pre, remaining Gate and remaining Up exponents (i32), then Gate, Up and Down mantissas (i16). These are registration data for possible inference variants. No test requests are used in this step.
