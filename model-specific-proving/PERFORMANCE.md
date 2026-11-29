# World BitZ performance measurements

## 512-row FP119 comparison

Measured on 2026-11-26 using revision `2450c70a0`, real Qwen3-0.6B weights, the first layer, 1,024 tokens, and 4 threads. World BitZ uses 512 rows and FP119 (modulus `2^119 - 69`). The 512-row setting was selected for this comparison; the code default at that point was 128 rows. The proving and verification times below exclude weight loading and initial model-digest computation.

| Item | 1st layer only | 1st layer + final RMSNorm + Top-K | Difference |
|---|---:|---:|---:|
| proof generation | 33.25 seconds | 36.14 seconds | 2.88 seconds |
| Verification | 1.62 seconds | 2.77 seconds | 1.16 seconds |
| proof data | 102.77 MiB | 108.83 MiB | 6.06 MiB |
| BitZ bit array | 392 MiB | 416 MiB | 24 MiB |

Top-K is the top 8 candidates for the last position. When measuring only the first layer, we used a measurement path that verifies the output of layer as a public value. Differences include proofs that connect outputs and differences in BitZ grouping. The amount of proof data is the total of PCS data and proof messages, and the size of a completely serialized file has not been measured.

The breakdown of the 36.14 seconds including Top-K is 17.63 seconds (49%) for BitZ's evaluation request aggregation and evaluation proof, 11.94 seconds (33%) for model reverse order proof, 3.57 seconds (10%) for commitment generation, and 3.00 seconds (8%) for others. Since 17.63 seconds includes processing on the Atlas side, the time taken by GKR alone cannot be determined from this value.

### Estimated total of 28 layers

Multiplying the actual measurement of only the first layer by 28 and adding the difference when including the final RMSNorm and Top-K, **proof generation is approximately 15 minutes 34 seconds, verification is approximately 46 seconds, and proof data is approximately 2.82 GiB**. The bit array of BitZ is approximately 10.7 GiB. Since model weights, forward pass records, PCS work area, etc. are added to this value, the required RAM of the machine will be estimated separately. The actual measured peak of 1st layer + Top-K is approximately 2.89 GiB. The peak RAM and proof time for all 28 layers have not been measured because the way groups are packed together and how memory is used changes in all 28 layers.

 The breakdown of proof generation is approximately 7 minutes 50 seconds for BitZ evaluation processing, approximately 4 minutes 52 seconds for model reverse order proof, approximately 1 minute 35 seconds for commitment generation, and approximately 1 minute 17 seconds for other operations. If the evaluation process is halved, the total time will be approximately 11 minutes and 39 seconds. If both the evaluation process and the model's reverse order proof are halved, it will take about 9 minutes and 13 seconds. Both examples are calculated from time allocation.

## Measurement before and after rewriting on 2026-11-26

Real Qwen3-0.6B weights, 14 fractional bits, 4 threads, and 18 GiB host RAM. Includes all 28 layers and Top-K (K=8) at the last 4 positions. Proving and verification times exclude weight loading and model construction. Memory was measured across the entire process, from startup to exit, using macOS `/usr/bin/time -l`. Each condition was run once. Each pair of compared rows uses the same input token sequence.

| token | code | proof generation | verification | maximum RSS | peak memory footprint |
|---:|---|---:|---:|---:|---:|
| 128 | Before rewriting `8f2b62da5` | 109.95 seconds | 16.64 seconds | 5.91 GiB | 7.29 GiB |
| 128 | Rewriting in progress `fa0ce971a` | 103.47 seconds | 15.88 seconds | 7.21 GiB | 7.73 GiB |
| 128 | After Lookup split `9c4eeeacd` | 86.28 seconds | 13.18 seconds | 7.35 GiB | 5.90 GiB |
| 256 | Before rewriting `8f2b62da5` | 224.46 seconds | 28.55 seconds | 6.34 GiB | 12.16 GiB |
| 256 | Rewriting in progress `fa0ce971a` | 213.86 seconds | 26.87 seconds | 7.54 GiB | 13.32 GiB |
| 256 | After lookup split `9c4eeeacd` | 176.33 seconds | 22.96 seconds | 5.22 GiB | 10.26 GiB |

The IDs and logit of all candidates matched for both input sizes, and verification was successful in all trials. Compared to before rewriting, generation and verification time is reduced by about 20% for both sizes. Maximum RSS increased by 1.44 GiB with 128 tokens and decreased by 1.12 GiB with 256 tokens. The peak memory footprint has decreased for both sizes. The contribution of each change and the required RAM for independent verification are not known from this comparison.

The SHA-256 string of input token IDs concatenated with one space is `6a73bc44eec9211f621f8a6719123ba361dec5af7600a996fc633a6ac1c4a7d1` for 128 tokens and `35c4db5de994d3ebb24de790b9316a0cd24002f6357e823dda2a26879fefe974` for 256 tokens.

### 2,048 tokens, first 2 layers

We used the first two layers from the same Qwen3-0.6B real model weights, and included the final RMSNorm and the last four positions of Top-K. 4 threads. Normal measurement took 171.22 seconds to generate, 20.30 seconds to verify, maximum RSS 7.94 GiB, and peak memory footprint 9.14 GiB. It is not used for conversion to a total of 28 layers. The SHA-256 of the input column is `26dcf673c37e938b37cea83988183fe7f15a38a3faa73425fd014e6abba59c5f`.

The same input breakdown was re-created separately in a temporary build with stage timing added. Generation 160.82 seconds, verification 16.22 seconds, maximum RSS 6.52 GiB, peak memory footprint 9.01 GiB. Normal measurement and Top-K ID/logit matched, and verification was successful. The breakdown in this section compares to the total temporary build time.

| proof generation interval | time |
|---|---:|
| Creating forward pass and proof data | 15.23 seconds |
| Top-K public upper bound, candidate selection, evaluation reduction | 2.48 seconds |
| BitZ commitment generation | 2.56 seconds |
| Proof of model's reverse order | 38.79 seconds |
| Sumcheck of Lookup public table | 0.62 seconds |
| Partial sum for splitting Lookup | 0.26 seconds |
| Sumcheck to connect Lookup addresses | 17.40 seconds |
| Aggregation of BitZ evaluation request on Atlas side | 11.08 seconds |
| World BitZ's GKR | 58.59 seconds |
| World BitZ PCS opening | 6.14 seconds |
| World BitZ Others | 7.25 seconds |
| Others | 0.41 seconds |
| **Total** | **160.82 seconds** |

The Lookup corresponding to the largest attention tile has 20 cell variables, 6 addresses, and 32 reads, divided into two groups of 16 items each. The World BitZ proof has 51 groups, and the total of the transcript payload and hints is 1,730,148,288 bytes (1.61 GiB). This size does not include proof messages on the Atlas side or additional data when converted to files.

| Section measured during verification | Time |
|---|---:|
| Reduction of Top-K evaluation | 2.12 seconds |
| Verifying the model's proof of reverse order | 0.81 seconds |
| Lookup validation | 0.08 seconds |
| Aggregation of BitZ evaluation request on Atlas side | 0.95 seconds |
| World BitZ GKR verification | 0.23 seconds |
| World BitZ PCS opening verification | 0.77 seconds |
| Section for which breakdown is not available | 11.27 seconds |
| **Total** | **16.22 seconds** |

In the range of temporary build RSS obtained at 2 second intervals, the maximum amount was 5.16 GiB for Top-K evaluation reduction, 4.80 GiB for commitment generation, and 1.86 GiB for Lookup address side. Since peaks within the interval or interval before the start of sampling are not included, the process that produced the maximum RSS of the entire process is not specified.

### 1,024 tokens, 28 layers of compressed recording and BitZ regeneration

Temporary measurement using `9c4eeeacd`. Qwen3-0.6B real model weights, 14 bit fraction, 4 threads. We ran a total of 28 layers and a final RMSNorm with two types of token sequences, and selected the top 8 candidates at the final 4 positions. The integer sequence is encoded with a width determined from the minimum and maximum values of the actual data, preserving the existing compressed Lookup address and layer boundaries. The QK score, the output of Norm and SiLU, the concatenation result of Attention, and the output of the first residual addition were excluded from the stored quantities as candidates for reconstruction from the stored values. Compression is performed, expansion and reconfiguration with proof of reverse order are not measured.

| Item | Input A | Input B |
|---|---:|---:|
| Calculation record before compression | 9.84 GiB | 10.00 GiB |
| Calculation record after compression | 4.67 GiB | 4.72 GiB |
| Compression time for recording of all layers | 2.49 seconds | 2.68 seconds |
| 28 layers forward pass time | 85.66 seconds | 84.79 seconds |
| Candidate selection time for the last 4 positions | 0.084 seconds | 0.082 seconds |
| Actual data amount of BitZ bit string for 28 layers | 8.23 GiB | 8.32 GiB |

For input A, the compressed record was discarded after each layer was measured. For input B, the compressed array and the boundaries of all layers were held in RAM until candidate selection was performed. The maximum RSS of the entire process for input B is 6.26 GiB, and the peak memory footprint on macOS is 7.73 GiB. Includes weight loading and workspace during forward pass. The BitZ bit string row is the total of all data generated for each layer, and does not include group margins, final RMSNorm, and Top-K.

Using the actual data extracted from the first layer of input A, we regenerated a 32 MiB BitZ group containing about 13.08 MiB of one-hot. We obtained the same bit string and commitment route as the original, and verified the opening generated with fixed evaluation weights. This group has not completed the aggregation of Atlas-wide evaluation requests.

| 32 MiB BitZ group processing | Actual measurement |
|---|---:|
| Bit string regeneration | 0.118 seconds |
| Regeneration of commitment | 0.027 seconds |
| Opening | 1.40 seconds |
| GKR | 1.16 seconds |
| Opening verification | 0.234 seconds |
| BitZ Transcript and Tips | 32.35 MiB |

Commitment generation and opening for the same group were also measured in a separate process that did not read the weights. Maximum RSS is 0.72 GiB, peak memory footprint is 0.70 GiB. Simply converting a bit string of 8.23–8.32 GiB into a unit of 32 MiB and applying the regeneration time of one group is approximately 39 seconds. The time will vary depending on the actual number of groups, bit string distribution, and buffer reuse.

To determine whether it is within 10 GiB, it is necessary to measure the peak by including the proof of reverse order using compressed recording, Lookup, aggregation of evaluation request, the buffer remaining when processing multiple groups, and the output of proof in the same series of executions. Proof generation time for all 28 layers and verification including Top-K have not been measured.

The SHA-256 string of input token IDs concatenated with one space is `13588a54268bb503143af05e80c7d8feb2c7a8abb5d93a37ccc1c176a524e67a` for input A and `79e724f9efad851baf5032970a136a16a96bfe1cc1deab60ed31f300940e9273` for input B.

#### What we learned from this measurement

- Instead of preserving the bit strings and commit state of all groups, there is an idea to leave the root after the first commit and recreate the target group just before opening. The repack and recommitment of the group I tried took a total of 0.146 seconds, about 10% of the opening time. [Keep current commit state](src/protocol/opening.rs#L391)
- The difference in compressed recording between inputs is approximately 58 MiB. Approximately 51 MiB of this was a record of Softmax inputs exceeding the range of the Lookup table. Softmax's Lookup address itself had the same capacity. When estimating the capacity after compression, look at the price range for this excess even if the number of tokens is the same.
- Even after compression, the fixed-point rounding result, the remainder of the rounding, and the remainder of the rounding of the QK product of Attention occupy a total of about 3 GiB. If you want to further reduce the overall size, check when you will finish using these three types of proofs for reverse order, and the cost of partially recalculating them instead of retaining them.
- The current code adds the processed BitZ group proof to `bit_proofs` and returns it all together at the end. Even if the group is regenerated, as long as the proof is stored in RAM, this memory increases each time the group is processed. Since it was 32.35 MiB for one group, we will consider whether proof can be written out for each group in a 10 GiB design. The proof size for all groups is not estimated from this one point. [Keep proof data](src/protocol/opening.rs#L416)

### Proof with file output of 1,024 tokens and 28 layers in total

Qwen3-0.6B real model weights, input A, fractional part 14 bits, 4 threads, Top-8 in the last 4 positions. The execution host is a 18 GiB Mac. BitZ is the default value for this measurement: **128 rows/FP121**. I timed the generation details with a temporary build equivalent to `c9e2ecfea`, and verified the same proof file with a separate process built from `4cf4405ee`. The candidate ID and logit of Top-8 matched the trial that measured only the forward pass of the same input.

| proof generation interval | time |
|---|---:|
| forward pass, compress recording, write to temporary file | 62.12 seconds |
| Top-K candidate selection and proof reduction | 2.29 seconds |
| BitZ's first pack and commit | 62.44 seconds |
| Proofing the model's reverse order and restoring records | 206.40 seconds |
| Lookup | 89.53 seconds |
| BitZ repack and recommitment | 59.79 seconds |
| Aggregation of BitZ evaluation request on Atlas side | 66.15 seconds |
| BitZ opening main implementation | 385.69 seconds |
| Exporting generated BitZ proof | 17.67 seconds |
| Others | 10.74 seconds |
| **Total** | **962.81 seconds** |

All 264 groups of BitZ matched the initial root when regenerated. Of the 385.69 seconds of opening main implementation, GKR took 316.97 seconds and PCS processing took 33.32 seconds. Generation time includes file writing and excludes weight loading and model building. Memory was measured from loading weights to completion using macOS's `/usr/bin/time -l`, and the maximum RSS was 3.59 GiB and the peak memory footprint was 5.28 GiB.

Verification in an independent process was successful in 85.23 seconds. Maximum RSS is 3.17 GiB, peak memory footprint is 3.00 GiB. Weight loading and model construction were also excluded from the verification time.

 The proof file is 8.35 GiB, and the temporary file for regenerating the BitZ group is 6.96 GiB. In the second half, both are placed concurrently on disk. File output reduces the cost of storing group proofs in RAM. With this BitZ setting, the folding result for each column is sent 16 bytes at a time, so for a group with 128 rows and approximately 2.1 million columns, this part alone is 32 MiB. For the previous 1 layer measurement of 512 rows/FP119, refer to the comparison measurement above.

#### What we learned from measuring all layers

- **Memory peak occurred before opening.** In the middle of proving reverse order, the peak up to that point was already around 5.3 GiB. In sampling during the second half of the opening, the memory usage of the process remained at about 2.6 to 2.7 GiB even though the number of proof files increased, and did not reach its peak until the end. It is not specified which process before opening reached the maximum.
- **The overall cost of regeneration was approximately 60 seconds.** The estimated time from individual measurement for one group was about 39 seconds, but the total time including reading from the temporary file was 59.79 seconds, or about 6% of the generation time. GKR alone took 316.97 seconds, accounting for approximately 33% of the total.
- **The size of the proof saved from RAM strongly depends on the row count of BitZ.** In the first group, transcript was 32.01 MiB and hints were 0.34 MiB. If we pack the same amount of bits, the column count will be reduced to about 1/4 for 512 rows, so the portion sent per column will also be reduced by the same ratio. The default value was changed to 512 rows/FP119 after measurement (`1b91cf941`). The measurements for all layers after the change are recorded in the next section.
- **Exchanged for disk space.** At the end of generation, there were 8.35 GiB of proof and 6.96 GiB of temporary data on disk almost concurrently, using about 15.3 GiB in total. The 5.28 GiB this time is the value measured for the generation process on an 18 GiB Mac, and does not measure the RAM required for the entire machine.

### Measurement of total 28 layers with 512 rows, FP119, 11 threads

I timed the implementation of `d60fabad5` with a temporary build. The model, input, Top-8 settings, and time/memory measurement range are the same as the previous 128 line/FP121 measurement. I specified `RAYON_NUM_THREADS=11` to match Mac's 11 cores (performance 5, efficiency 6). Table differences include all BitZ row count, field, and thread count changes. Candidate ID and logit were the same as last time.

| Proof generation section | 128 rows, FP121, 4 threads | 512 rows, FP119, 11 threads |
|---|---:|---:|
| forward pass, compress recording, write to temporary file | 62.12 seconds | 47.95 seconds |
| Top-K candidate selection and proof reduction | 2.29 seconds | 2.33 seconds |
| BitZ's first pack and commit | 62.44 seconds | 59.17 seconds |
| Proofing and restoring the model's reverse order | 206.40 seconds | 176.73 seconds |
| Lookup | 89.53 seconds | 65.65 seconds |
| BitZ repack and recommitment | 59.79 seconds | 56.24 seconds |
| Aggregation of BitZ evaluation request on Atlas side | 66.15 seconds | 87.16 seconds |
| BitZ opening main implementation | 385.69 seconds | 217.26 seconds |
| GKR | 316.97 seconds | 183.46 seconds |
| Export generated BitZ proof | 17.67 seconds | 4.55 seconds |
| Others | 10.74 seconds | 8.16 seconds |
| **Total** | **962.81 seconds** | **725.18 seconds** |

Generation time was reduced by 237.62 seconds. GKR alone reduced the time by 133.51 seconds, accounting for approximately 56% of the total reduction. On the other hand, the aggregation time for BitZ evaluation requests on the Atlas side increased by about 21 seconds. The maximum RSS of the generation process is 5.10 GiB, and the peak memory footprint is 5.49 GiB. CPU sampling at 5 second intervals recorded approximately 10.3 cores during Lookup. The entire process, including loading the weights, took an average of about 5.0 cores of CPU time divided by real time.

All 264 group recommitments matched the first route. The first group had 8.01 MiB of transcripts and 0.34 MiB of hints. The proof file is 2.16 GiB, which is about 26% of the previous value. The temporary file for generation was 6.96 GiB, and the total disk usage at the end of generation was about 9.13 GiB.

All 264 groups were successfully verified using a separate process. The verification time was 28.34 seconds, the maximum RSS was 3.10 GiB, and the peak memory footprint was 2.95 GiB.

#### Usage history per core

Viewed the CPU history of 11 cores taken on 2026-11-26 14:42:10 (JST). While there are periods where multiple cores maintain a high load, there are also periods where multiple cores drop significantly to concurrent status. There are places where short peaks appear on some cores while other cores have low loads. Even in execution with 11 threads set, the amount of processing that goes to parallel varies depending on the time period.

The image is the history of each core, and it is not possible to determine the usage rate of the proof process alone or the correspondence with the processing interval from the image. Next time, we will record the start and end times and CPU usage rates of the processing sections at the same times, and associate the points where the entire core is down and the points where only some cores are active with the processing sections.

#### Processing that can be reduced with BitZ aggregation and temporary file

- **Create evaluation of row dimension from original integer and Lookup address.** Aggregation scans the bit plane and adds each set bit in a field. In the range proof, an interval where the bit coefficient is proportional to a power of 2 can be obtained by multiplying the original integer of that interval by the weight. Lookup can directly subtract the coefficients of the corresponding one-hot plane from the address delimiter. Match the evaluation for the original bit string even if the coefficients and padding are different. The bit string to commit, evaluation point, and verification procedure are used as is. [Evaluation calculation](src/protocol/opening.rs#L457)
- **Read the same Lookup address once and pack the delimiters belonging to the same group together.** The current temporary file saves the address string once. When repacking, each section is read and decoded from the same offset. By grouping delimiters with offsets within the file, you can avoid duplicate reads and address expansions within the same group. [Repack from temporary file](src/protocol/opening.rs#L224)
- **Requests with the same row dimension evaluation point are added together before being passed to Sumcheck.** The same evaluation point may be used to separate Lookups. The current code constructs a 512-element projection and evaluation point weight for each request, even within the same group, and folds them separately in Sumcheck. The same Sumcheck polynomial can be calculated with fewer columns by assigning random coefficients to each request in the original order and then adding the projections of the requests with matching evaluation points in the row dimension. The weight of the final column dimension is also constructed from the original request. The amount of reduction depends on the number of requests that share evaluation points within the group. [Lookup evaluation request](src/protocol/lookup.rs#L343) · [row dimension aggregation](src/protocol/opening.rs#L422)
- **Pack the integer representation on the temporary file side.** A record for a range proof sorts the integers using the width allowed by the proof. Signed records store the difference from the minimum value, and the padding value can be reconstructed from the position. The temporary file size and read/write can be reduced while maintaining the width and bit string used for proof. It has not been measured how much of the 6.96 GiB will be reduced. [Save integer](src/protocol/opening.rs#L334)

#### Calculations that can be reused in Attention and Lookup

- **Calculate the evaluation of V shared by GQA once for each KV head.** In the reverse order proof of attention, each query head using the same KV head re-evaluates V at a common channel evaluation point. By reusing the array of V folded in the channel direction in the KV head, the sum of products of this process can be reduced from approximately 58.72 million items to approximately 29.36 million items for a total of 28 layers and 1,024 tokens of Qwen3-0.6B. Qwen3-0.6B has a query head of 16, a KV head of 8, and a head width of 128. Sumcheck and evaluation point for each query head are the same. Time not measured. [V evaluation](src/layers/attention.rs#L515)
- **Attention output projection and head-specific evaluation share the sum of products in the token direction.** The current code restores the concatenated array of AV results and folds it in the token direction with the proof of the output projection. After that, the AV results of each head are reread at the same token evaluation point and the scalar is evaluated. If you fold the token direction once for each head and concatenate the results and pass it to the output projection, you only need to fold the remaining channel directions after projection. With a total of 28 layers and 1,024 tokens, it is expected that rereading of approximately 58.72 million AV result elements and restoration of connected tensors can be omitted. Time not measured. [Restoring connection results](src/layers/attention.rs#L380) · [Output projection and evaluation of each head](src/layers/attention.rs#L492) · [Transferring evaluation points of linear layer](src/layers/linear.rs#L194)
- **Calculate the partial sum of the divided Lookup from the histogram.** Scan all read addresses first, create a weighted histogram, and perform a Sumcheck on the front side. Currently, when dividing, the same address is rescanned to find the partial sum of each set. If the histograms for each pair are retained in the first scan and the sum is used for Sumcheck on the front side, the partial sum after the challenge is determined will be the inner product of each histogram and the weight of the address evaluation. For 18-bit tables, a dense histogram is 4 MiB per pair, so use it depending on the number of pairs and the size of the table. The partial sum for division was 2,048 tokens and 0.26 seconds for the first two layers, so it has not been measured whether the importance increases for all layers. [Initial scan](src/protocol/lookup.rs#L208) · [Rescan for partial sum](src/protocol/lookup.rs#L254)

#### Arrays that can be omitted in proof of attention

- **Write the QK sum-of-products row directly to the final buffer.** The QK proof of causal attention copies the 128-element cumulative sum of products to `Vec` and adds its contents to another `Vec` every time a key is imported. If you copy directly from the sum of products to the final buffer, you can save about 459,000 calls to the temporary `Vec` location and about 896 MiB worth of intermediate copies on the source with a total of 28 layers, 16 heads, and 1,024 tokens. The actual number and time of allocation after optimization by the compiler has not been measured. [QK sum of products ](src/layers/attention.rs#L424)
- **Keep QK's query-side weights as a row dimension array.** All 128 channels in the same token row use the same weight. The current `Column::source` is expanded to all cells during the first folding. With the existing `Column::axis`, only the row weights can be collapsed. For 1,024 tokens, the array after the first folding will be approximately 1 MiB to 8 KiB per head. [QK weight column](src/layers/attention.rs#L445) · [row dimension column](src/protocol/sumcheck.rs#L422)
- **Do not expand weights in Softmax tile evaluation, and evaluate excess weights in the same scan.** To evaluate tile addresses and table values, weights for all cells are expanded, and weights that exceed the table range are evaluated in another scan. If we calculate the weight for each cell from the row and column weights and add the existing three items and the excess to concurrent, we can save the entire weight expansion and another scan. For a square 512x512 tile, the weight for all cells is 4 MiB. For tiles with no excess content, reading of the excess content is omitted as is currently the case. Time not measured. [Softmax tile evaluation](src/layers/softmax.rs#L407)

#### Aggregating V evaluation requests and exponentiating BitZ columns

- **V shared by GQA can summarize evaluation requests only in the token direction.** Evaluation requests to V of query heads that refer to the same KV head have the same evaluation point on the channel side, and differ only in the evaluation point on the token side. First, create an array that folds V with a common channel evaluation point, and summarize evaluation requests on that array. If you connect the original channel evaluation point to the token evaluation point after aggregation, you can pass the evaluation request to the next V projection. With 1,024 tokens in Qwen3-0.6B, this aggregation goes from 131,072 elements per KV head to 1,024 elements, and Sumcheck goes from 17 rounds to 10 rounds. There are 224 locations in 28 layers. The same convolution results as in "Evaluation of V shared by GQA" above can be reused, but what is reduced here is the aggregation Sumcheck in the latter stage. Review the exchange and conditions of the evaluation point after the change, and measure the execution time. [evaluation request for V](src/layers/attention.rs#L554) · [aggregation of K and V](src/layers/attention.rs#L584) · [general purpose aggregation](src/protocol/sumcheck.rs#L198)
- **Omit column-by-column exponent calculations that are not used in BitZ's proof generation side.** The dependent `prover/src/fold.rs` sends the folding value of each column, and then calculates the elements for all columns using that value as an index. The following `prover/src/reduce.rs` uses an element for each row and a challenge, and the verification side uses an element for each column and its evaluation value `e0`. By separating the internal processing on the proof generation side, the exponent calculation and `e0` calculation for each column on the proof generation side can be omitted while maintaining the folding value to be sent and the `e0` check on the verification side. This time, the 264 groups of 512 rows and 32 MiB class correspond to approximately 138 million index calculations. This is a change on the BitZ side, and with the current timekeeping, it is included in the opening time of about 10 seconds excluding GKR and PCS, so there is no hope that this alone will shorten the time by several minutes.

#### From MLP activation to input aggregation

- **SiLU and the process of multiplying the result by up projection are handled by the same Sumcheck.** In the current gated MLP, first create an evaluation request from the element-wise product Sumcheck to the SiLU output, and use another Sumcheck to prove the connection to the SiLU expression and Lookup. Both pass through the padded area of `1,024 × 4,096` for 1,024 tokens of Qwen3-0.6B. There is a candidate for substituting the SiLU formula into the product formula and checking the existing sign, address, and range constraints using the same Sumcheck. Maintains the product rounding remainder and SiLU lookup and range proof. The intermediate evaluation request to the SiLU output and the restored output array can be eliminated, while degree is expected to increase from the current 3 and 4 to a maximum of 5 in the fused expression. The speedup and soundness of Sumcheck itself have not been verified. [Elementwise product](src/layers/linear.rs#L242) · [SiLU formula](src/layers/mlp.rs#L149) · [Current connection](src/layers/mlp.rs#L353)
- **If you issue gate and up requests from the same Sumcheck, the MLP input evaluation can also be shared.** When the evaluation points of gate output and up output are aligned, both linear layers only fold the channel side while keeping the token evaluation point. You can create an array that folds the input in the token direction once, use it in the proof of both projections, and finally combine the requests for the input only in the channel direction. With Qwen3-0.6B, 1,024 tokens, the target of this aggregation will go from 1,048,576 elements to 1,024 elements, and Sumcheck will go from 20 rounds to 10 rounds. One location each for a total of 28 layers. The condition is that the evaluation points are aligned in the previous change, and the overall time has not been measured. [Token evaluation point maintained by linear layer ](src/layers/linear.rs#L204) · [Aggregation to MLP input](src/layers/mlp.rs#L369)

#### Shared computations and checks found during reinspection

- **Softmax and QK evaluate the same tile at the same evaluation point.** Softmax limits the end evaluation point to tiles and evaluates addresses, table values, and range excesses. Immediately after, QK restricts the same points to tiles again and evaluates the score and rounding remainder. By sharing the tile evaluation points and the row/column weights and performing the sum of products for each array at once, the process of recreating the points and weights can be omitted. For a 512 x 512 tile, the row and column weights are 16 KiB. The order in which proof messages are sent can be maintained. Time not measured. [Softmax tile evaluation ](src/layers/softmax.rs#L407) · [QK tile evaluation ](src/layers/attention.rs#L558)
- **Share Lookup address storage location with compressed trace and BitZ regeneration.** The same address sequence is saved in the layer's compressed trace for reverse order proofs and in the temporary file for BitZ regeneration. By keeping the already compressed address sequence in one place and referencing it from both sides, you can avoid having to pack it a second time and write it to a temporary file. The combined address of Softmax and SiLU was approximately 0.77 GiB when measured with compressed recording. If this plan were to hold it in RAM until BitZ processing, the memory in the latter half would increase in exchange for reading and writing, so the peak would also be measured. [Compress trace](src/models.rs#L286) · [Record for BitZ regeneration](src/protocol/opening.rs#L283)
- **FP121 constant remains in Softmax range determination.** field has been changed to FP119, but `Soft::new` compares the upper bound of the range with the literal `121`. Candidate to use field `MODULUS_BITS` for judgment. I don't see any impact on the Qwen3-0.6B bench this time. Validate boundaries when making changes. [Softmax range determination](src/layers/softmax.rs#L111) · [Field definition](src/protocol/field.rs#L13)

## Designing the next implementation

The standard is Qwen3-0.6B real model weights, 28 layers in total, 1,024 tokens, Top-8 in the last 4 positions, 512 rows/FP119, 11 threads. Generation 725.18 seconds, verification 28.34 seconds, peak generation 5.49 GiB, proof file 2.16 GiB, temporary file 6.96 GiB. Assumes default values for Sumcheck chain, quantization, and BitZ between layers, and file output in group units.

### Generate the same proof with less computation, reading and writing

1. **Softmax range determination.** Replace the fixed value `121` of `Soft::new` with `MODULUS_BITS` of the field to be used. Check the boundaries of the decision equation and its acceptance with the current model settings. [softmax.rs](src/layers/softmax.rs#L111)
2. **Atlas side also calculates the evaluation of the row dimension when creating the bit string.** Assign mixing factors to evaluation requests in their current order before entering the second pack of file paths. Decode the range proof value or Lookup address once, and create partial sums of bit strings and rows in the same scan. Lookups in the same group share the same delimiter from the point where they read the address. Records with the same padding and all elements are treated as continuous sections, and only the boundaries with the actual data are processed individually. The padding value and the reference value for integer recording are treated separately. Compressed records in the range proof are released in record units. In the first commit, only the bit string is created using the same packer. After the root of the recommitment is matched, advance the row Sumcheck with the created partial sum. [Bit string generation](src/protocol/opening.rs#L286) · [Row Sumcheck](src/protocol/opening.rs#L727) · [File path](src/protocol/opening.rs#L897)
3. After the **row Sumcheck, add the coefficients of the same slot and same column evaluation point first.** Aggregation is performed by multiplying the bit-plane coefficients by the per-request mixing coefficient and the contribution of the row evaluation. The expansion of the common column weights is done only once at the end, using single column processing and subsequent doubling of coefficients in powers of two. Match the column coefficients passed to BitZ before and after aggregation. Used in conjunction with Lookup's existing weighted selection table. If the address storage destination is shared between the compressed trace and BitZ, the period for which the address is retained will be extended, so the effects of repacking and projection fusion are treated separately. [Lookup projection](src/protocol/opening.rs#L626) · [Terminal coefficient](src/protocol/opening.rs#L773)
4. **Attention work array and evaluation sharing.** Copy the QK sum of products directly to the final buffer, with the query weight as a row dimension column. Softmax and QK terminations share the same tile limit points and row/column weights. Summarizes the evaluation of scores, addresses, table values, excess and rounding remainders while preserving padding. In the output projection, the token direction is folded for each head, then concatenated, and reused for subsequent head evaluation. V folds the channel direction once for each KV head and shares it among all query heads. [attention.rs](src/layers/attention.rs#L380) · [softmax.rs](src/layers/softmax.rs#L407) · [linear.rs](src/layers/linear.rs#L194)

### Reduce internal processing of World BitZ

- **GKR generation does not create a top layer that is not used by the caller.** Stop the pile of wood when all the children on the top row are finished. The intermediate layer used for proof is maintained, and the current calculation is left in the call that requires the top layer value. 512 rows and 524,288 columns, resulting in 524,288 multiplications and 8 MiB less temporary output per group. Since the existing `gkr` patch alone does not know the caller's intention, World BitZ's `prover` side also needs to be changed to use a generation-only entrance. The exponentiation of the column not used on the generation side found earlier and the calculation of `e0` are also combined in the same change range. The folding value to be sent and the validation checks are maintained. [Tree of stacks](vendor/world-bitz/gkr/src/lib.rs#L875)
- **Sumcheck after GKR borrows the original weights until the first column round.** After collapsing the rows, the multiplier applied to all columns is the same, so aggregate the round coefficients using the original column weights and multiply the coefficients by the common multiplier. Generate the weights for the next round directly after getting the challenge. Typically, in an upper bound group, the first new weight array created will be 8 MiB to 4 MiB. Contains within the existing `post_gkr` patch. [Row folding](vendor/world-bitz/post_gkr/src/projected.rs#L61) · [Column weight expansion](vendor/world-bitz/post_gkr/src/bounded.rs#L129)
- **Sharing the same fixed base power table.** In addition to the above generation change and concurrent, if the dependent API allows it, separate the same generation and window width tables from the main implementation and shape-specific parameters. If the cost of adding a shared API is not worth it, reuse setups only between groups with matching shapes. It can also be applied to the verification side. Since the effect is to omit table reconstruction, the adoption or rejection of this method is determined by taking into account the capacity of the table to be maintained across all groups. [Generation side setup](src/protocol/opening.rs#L911) · [Verification side setup](src/protocol/opening.rs#L999)
- **GKR bit transposition is determined by comparing time and peak.** Currently, we typically have 32 MiB transposed copies per group in the upper bound to serialize GKR references. The idea of directly writing the original and transposed format at the time of packing eliminates the need to scan the entire file for transposing, but it leaves space for the copy, which overlaps with the recommitment as it is secured quickly. The idea of transposing only the necessary tiles reduces capacity, but there is the cost of regenerating the same tiles between rounds of GKR. Compare the overall GKR time and peak, and also see the margin that can be secured to reduce recalculation of lower products. [Transpose GKR](vendor/world-bitz/gkr/src/lib.rs#L284) · [Recalculate lower product](vendor/world-bitz/gkr/src/bounded.rs#L186)

###  Change Sumcheck to a form that can share evaluation points

5. **GQA limits V aggregation to token direction.** Use the shared V above. Only the token coordinates of requests with matching channel points are aggregated, and the same channel points are connected to the end of the aggregation and passed to V projection. With 1,024 tokens, 224 aggregations will take 10 rounds instead of 17. Verify the agreement between the fixed channel evaluation and the terminal V evaluation. [attention.rs](src/layers/attention.rs#L554)
6. **Fuse SiLU and element product and share MLP input evaluation.** Substitute the SiLU formula into the unrounded product formula. Configure Sumcheck and PoW according to the degree after fusion, including sign, range, Lookup, and fraction verification. At the end of the same round, take out the gate and up evaluation requests and pass the same token evaluation point to both projections. Both projections share the evaluation in the token direction of the MLP input, and the input aggregation is made into 10 rounds in the channel direction. Compare the cost of one round that increases due to fusion and the cost of intermediate sequences and Sumcheck that disappear. [mlp.rs](src/layers/mlp.rs#L337) · [linear.rs](src/layers/linear.rs#L242)

### Candidates to be judged separately from this implementation

- **Calculate the partial sum of the split Lookup from the histogram for each set.** Make a judgment by looking at the cost of partial sum and the amount retained for each set when measuring all layers. Under different conditions for the first two layers, the partial sum was 0.26 seconds. [lookup.rs](src/protocol/lookup.rs#L254)
- **Shrink the range proof and padding itself.** Pass the trace of the actual input through the current arrangement and choose the points where the number of groups and the amount of bits after padding are reduced. Parts where the upper bound as an integer and the range proof conditions change will be reviewed separately.

### Verification and measurement

In the modification that generates the same proof, the bit string, commitment root, Sumcheck round polynomial, and terminal value are checked against the current route using fixed inputs. GQA and MLP, which change the evaluation point, compare the fixed-point output/Top-8 with the verification results to confirm that each intermediate value is correctly connected to the next expression. Includes padding, multiple KV heads, and gated and ungated routes.

BitZ changes match the final column coefficients with each round of mixing coefficients, commitment root, and row Sumcheck with a fixed evaluation request. GKR and the subsequent Sumcheck also check the transmitted value and the final evaluation request. Processing that depends on the size of the BitZ side usually compares the upper bound group and the fractional group.

The total includes all 28 layers of Qwen3-0.6B, 1,024 tokens, and Top-8, and is measured under the same conditions before and after the change. The sections where repacking and projection are performed together are summed and compared, and the recommitment, row Sumcheck, terminal coefficient, GKR, Sumcheck after GKR, and PCS are recorded separately. Attention, MLP, Lookup, verification, CPU usage, peak memory, proof and temporary file capacity, and number of groups are also recorded. Reconsider the comparison source, including the most recent changes, based on a value within 10 GiB. 725.18 seconds is referred to as a past actual measurement value.

### Comparison after integrating repack and row dimension evaluation

The actual weights of Qwen3-0.6B, the first 2 layers, 512 tokens, and the last 4 positions of Top-8 were compared using the file-backed route. The Top-K section has 2 positions and a vocabulary of 16,384. 14-bit fractional part, 512 rows, FP119, Rayon 11 threads. Each version was run once on the same Mac using the optimized Cargo test profile. Excluding weight loading and model building from the generation/verification time, the peak was measured by `/usr/bin/time -l` for the entire process including loading and validation. The SHA-256 of the input token file is `697bd13d1dbca07839d2b440e71027398720d5b37a55bb26553c576919ffc207`.

| Measurement section | Previous all layer measurement point `d60fabad5` | Previous `a737518ba` | This time `cffded2db` |
|---|---:|---:|---:|
| proof generation | 25.91 seconds | 24.38 seconds | 23.23 seconds |
| First and second pack commit and evaluation aggregation on Atlas side | 6.03 seconds | 5.40 seconds | 3.78 seconds |
| World BitZ entire opening | 6.28 seconds | 6.01 seconds | 5.90 seconds |
| GKR main implementation | 4.75 seconds | 4.60 seconds | 4.54 seconds |
| Sumcheck after GKR | 0.187 seconds | 0.190 seconds | 0.182 seconds |
| Verification | 3.31 seconds | 3.22 seconds | 3.24 seconds |
| peak memory footprint | 2.97 GiB | 2.91 GiB | 3.01 GiB |
| proof file | 70,560,766 B | 70,551,621 B | 70,551,621 B |

The change from the previous all-layer measurement point to the last time reduced the generation time by 5.9%, and this change shortened it by an additional 4.7%. Total 10.3%. This time, the biggest reduction was in the total of packs, commits, and evaluation aggregations on the Atlas side, from 5.40 seconds to 3.78 seconds. The new breakdown is: initial pack 1.259 seconds, two commits total 0.286 seconds, repack and row projection 2.173 seconds, row Sumcheck 0.037 seconds, and final column factor 0.024 seconds. The difference inside World BitZ is about 0.12 seconds, and since it is a single shot, it cannot be attributed to individual changes. No peak reduction throughout the process was seen in this comparison.

Verification of all three versions was successful, and the Top-8 candidate ID and logit matched. This time and the previous proof match in size and 64-bit file fingerprint (`67946d22f2c773d5`). The current method was used for GKR transposition. Total 28 layers, There is no re-measurement value for 1,024 tokens yet. If you want to re-measure the section, take the traces of `Atlas BitZ initial pack`, `Atlas BitZ PCS commitment`, `Atlas BitZ repack and projection`, `Atlas BitZ row Sumcheck`, `Atlas BitZ terminal columns` and World BitZ.

In this measurement, the repack and projection time was 2.173 seconds, and the row Sumcheck and terminal column coefficients were a total of 0.061 seconds. There is more room for shortening on the Atlas side in the decoding and array updates that create that input than in the row Sumcheck rounds. However, 2.173 seconds also includes reading from temporary file.

- **Columns with constant values are also grouped together when added to rows.** Currently, the weight is multiplied once for columns with constant values such as padding, but the same term is added to the output of up to 512 rows for each column. Columns that contribute to all 512 rows can be aggregated using scalars with one common term for each output evaluation point, and added together when creating the input for the row Sumcheck. If you only want to contribute to some rows, such as the last column, use normal partial addition. Effect not measured. [Projection of constant value column](src/protocol/opening.rs#L665)
- **Lookup addresses are now decoded once, but extraction of each delimiter remains for each purpose.** From the same 512-line buffer, projection and one-hot packs use the same shift and mask to extract the same delimiters. Both the bitword and evaluation output can be updated at the location where the delimiter is extracted. Even if there are multiple requests to be evaluated, only one separation is required for each cell. If you update the output concurrently, the cache usage will also change, so compare the actual times. [Bit word assembly](src/protocol/opening.rs#L365) · [Lookup projection](src/protocol/opening.rs#L682)

#### Effect of this change

The difference from the previous version is that proof generation is 1.151 seconds shorter, Atlas side pack/commit/aggregation is 1.623 seconds shorter, and World BitZ opening is 0.119 seconds shorter. The remaining section was 0.591 seconds longer. The rest includes processing on the model side, writing proofs, and processing outside of the trace target, so it is not possible to determine what has increased just by looking at the total of the intervals.

On the Atlas side, the previous version alone, including the repack, commit, and evaluation aggregation, took 3.630 seconds. This time, the repack and projection took 2.173 seconds, the row Sumcheck and terminal coefficient took 0.061 seconds, and the total time for the first time and recommitment was 0.286 seconds. Therefore, the current repack/recommitment/aggregation takes at most 2.520 seconds, excluding the initial commit time. Changes have also been made to the first pack side, and the effects of repack integration are not separated.

This internal change in World BitZ can be counted as eliminating calculations and arrays in the code, but in terms of data, the overall opening time was only shortened by about 2%. Sumcheck after GKR takes less than 1% of the generation time even in the previous version. Even if this is made lighter, the contribution to the whole will be small. The 0.09 GiB increase in peak is a one-time difference measured throughout the process, so it is unclear whether this change increased the peak or in which section the peak appeared. The main effect that can be seen from this comparison is time reduction on the Atlas side.

### Measurement of all 28 layers after integrating repacking and row dimension evaluation

We compared the actual model weights of Qwen3-0.6B, 1,024 tokens of input A, a total of 28 layers, and the last 4 positions of Top-8. Fractional part 14 bits, BitZ is 512 rows, FP119, matching all 11 cores of Mac `RAYON_NUM_THREADS=11`. Top-K has 4 positions and 16,384 vocabulary words. We compared all layer measurement values of the existing `d60fabad5` with a temporary measurement build using the source of `26d41e61c` with the same inputs and settings. Generation and verification in separate processes are done once each. Time excludes model loading and building.

| Section/data amount | Last time | This time |
|---|---:|---:|
| forward pass and compressed recording | 47.95 seconds | 55.14 seconds |
| Top-K candidate selection and evaluation reduction | 2.33 seconds | 2.35 seconds |
| First pack and commit | 59.17 seconds | 53.62 seconds |
| Model reverse order proof | 176.73 seconds | 171.65 seconds |
| Lookup | 65.65 seconds | 62.83 seconds |
| Repack/recommitment/evaluation aggregation and preparation on Atlas side | 143.40 seconds | 105.61 seconds |
| World BitZ opening | 217.26 seconds | 204.53 seconds |
| Constructing a tree of summation and reduction by GKR | 183.46 seconds | 172.55 seconds |
| Export generated BitZ proof | 4.55 seconds | 4.13 seconds |
| Others | 8.16 seconds | 8.45 seconds |
| **Total proof generation** | **725.18 seconds** | **668.30 seconds** |
| Verification | 28.34 seconds | 33.82 seconds |
| Maximum RSS for generation process | 5.10 GiB | 5.29 GiB |
| Peak physical memory for generation process | 5.49 GiB | 5.71 GiB |
| Temporary file for BitZ | 7,477,121,272 B | 6,095,282,552 B |
| proof file | 2,321,274,580 B | 2,321,138,518 B |
| Number of BitZ groups | 264 | 264 |

- **Proof generation was reduced by 56.88 seconds (7.84%).** Repack/recommitment/aggregation interval reduced by 37.79 seconds. This interval was compared by subtracting the World BitZ main implementation and the start of writing from the time from the start of each group to the start of writing. The details explicitly measured this time are: repack and projection 76.52 seconds, recommitment 4.68 seconds, row Sumcheck 1.05 seconds, column coefficient at the end 0.80 seconds, and other times within the interval 22.57 seconds. The first commit side was also reduced by 5.55 seconds. Since it includes multiple changes, it is not possible to attribute it to individual changes.
- **Temporary file decreased by 1.29 GiB.** The capacity of the temporary file for BitZ and the generated proof is 9.13 GiB to 7.84 GiB. The number of groups is the same, and the difference in proof size is about 133 KiB. This speed improvement is mainly due to the reduction in reading, writing, and computation when creating the same amount of bits.
- **The peak occurred immediately after entering the proof of reverse order.** With sampling at 2-second intervals, the maximum instantaneous value in that section was 5.57 GiB, and the cumulative peak reached 5.71 GiB in the same section. The maximum instantaneous value of physical memory taken during the second half of BitZ processing was 3.75 GiB. Simply reducing the work area of the BitZ main implementation is unlikely to reduce this execution peak.
- **Even with 11 threads, the usage rate varies depending on the stage.** The median process CPU usage in 2-second intervals is 1.68 for the first pack commit, 5.08 for reverse order proof, 8.92 for Lookup, and 6.60 for the second half of BitZ, assuming 100% for one core. The entire process takes 5.24 cores of total CPU time divided by real time.
- **Verification was successful in a separate process.** Top-8 candidate ID and logit were the same as last time. Verification time increased by 5.48 seconds. The cause could not be identified based on this measurement alone. The peak physical memory for verification is 2.92 GiB. The number of swaps for `/usr/bin/time -l` is 0 for both generation and verification.

#### BitZ placement obtained from the same forward pass

Using the actual proof width obtained from all 28 layers and Top-8 forward pass, we recalculated each candidate group with the current `Layout::finish`. No proof generation was performed. Assuming that the MLP width of 3,072 is divided from the current 4,096 columns into 2,048 columns and 1,024 columns, the original proof width is applied to the two areas as is.

| Arrangement | Number of groups | BitZ input capacity |
|---|---:|---:|
| Current | 264 | 8,448 MiB |
| For reference, declare all variable widths back to upper bound | 356 | 11,392 MiB |
| Remove padding from MLP range proof | 253 | 8,066 MiB |
| Remove padding from MLP's SiLU Lookup | 259 | 8,288 MiB |
| MLP range both proof and SiLU Lookup | 247 | 7,904 MiB |

The total capacity of the current slots is 8,440.89 MiB, and the increased capacity after packing into groups is about 7.11 MiB. There are only a few bits that can be omitted simply by adjusting the current packing method. The variable width has already omitted the equivalent of 92 groups. The next candidate, MLP padding removal, is estimated to omit 17 groups and 544 MiB while maintaining the current width. Simply multiplying the current BitZ-related time per group corresponds to about 24 seconds. Does not include additional evaluation requests, impact on forward passes or aggregations, or actual time and RAM.

In the proof after partitioning, the contribution of each partition and the contribution of public padding to the original evaluation point are reconstructed. Signed encoding with range proof has an offset in the padding. In one-hot corresponding to Lookup address 0, the value of a specific plane becomes 1. In both cases, the excluded range cannot be considered as zero in the bit string. This estimate is a comparison of placement candidates and does not include changes in proof. [Range encoding](src/protocol/opening.rs#L265) · [How to create MLP address](src/layers/mlp.rs#L100)

### Additional reduction candidates found during implementation

- **Pre-multiply by the coefficient of range proof column by column.** Direct evaluation of `54d8c98f7` multiplies the original integer by the common multiplier of the bit coefficients, and then multiplies the result by the column weight. Since both have the same column and 512 rows in common, by multiplying them first, in the non-zero cells in the range proof that use coefficients that are powers of 2, the multiplication can be reduced from 2 times to 1 time. Paths using arbitrary coefficients are handled using the original formula. The effect on real time has not been measured. [Integer evaluation](src/protocol/opening.rs#L523) · [Column and cell processing](src/protocol/opening.rs#L564)
- **Do not fully expand the evaluation weight of the column when requesting a specific cell of Top-K.** Top-K one-sided range proof tests the high-order bits of a candidate at evaluation points whose coordinates are all 0 or 1. In this case, there is one non-zero term in the weight of column dimension. Current aggregation creates a weight for the entire column, and even direct evaluation scans columns with zero weight. You can retain the column number, add only that column to projection, and write the coefficient of the final column dimension only at that position. If there is a normal evaluation request in the same slot, that scan will remain. The effect on the number of cases and real time has not been measured. [Request to specific cell of Top-K](src/protocol/output.rs#L267) · [Aggregation of BitZ](src/protocol/opening.rs#L689)

Implemented the above two items. Range proof is first multiplied by column weight and common multiplier. The 0/1 column evaluation point has a column number and weight 1, and is used for projection and the terminal column coefficient. The memory path and file path share a compact input record and packer. The memory path holds compact inputs in RAM. Speed and peak memory for all models have not been measured.

#### Findings after consolidating shared code

- **In the range proof, the final column coefficient also remains a power of 2.** The row dimension projection now uses an integer directly, but the column coefficients passed to BitZ after Sumcheck still remultiply the weight of the evaluation point for each bit plane. If the coefficient is a 16-bit interval that is a power of 2, the first product is multiplied by the column weight once, and the remaining 15 times are multiplied by doubling. The verification side also performs the same calculation. The amount of column coefficients written is the same, and the reduction due to doubling has not been measured. [Terminal column coefficient](src/protocol/opening.rs#L722)
- **In Lookup, column weights can be multiplied by 8 or 16 selection factors first.** Current projection subtracts the selection factor from the address and multiplies it by the same column weight for each cell. For regular 3- to 4-bit divisions, create a weighted coefficient table for each column, subtract the table for cells, and add them. If all 512 rows are processed, the multiplication here goes from 512 times per request and per column to 8 or 16 times. In short columns, we also compare the cost of creating the table. [Lookup projection ](src/protocol/opening.rs#L623)
- **The memory path holds compressed input and packed data concurrently.** Due to commonality, both memory paths are saved for each committed group, and the compressed input is released when the evaluation of the corresponding group is completed. The file path overlaps compressed input and packed data only in the opening group. The impact on the peak memory path for large inputs has not been measured. [Keeping and releasing commit state](src/protocol/opening.rs#L830)

Two cases of coefficient reuse were implemented. Lookup first multiplies the selection coefficients by weight for each column, then subtracts and adds the table in cells. The final column coefficient is doubled to combine the following planes, using a work area of 256 columns each. We tested that both regular column weights and single columns result in the same coefficient as traditional plane-by-plane multiplication. Time has not been measured for all models.

#### Scans remaining after coefficient reuse

- **Requests of the same slot and same column evaluation point are combined at the end.** Once the rows have been sumchecked, the contribution of the row evaluation points, which are different for each request, shrinks to a scalar. We can multiply and add the bit-plane coefficients by that scalar and then develop the common column weights. Requirements with different row evaluation points are also grouped together. The current code adds to the same output range for each request, so if there are three requests with the same conditions, the target range can be scanned once instead of three times. The coefficients passed to BitZ are the same as the random number assignment before aggregation. The number and time of applicable cases have not been measured. [Generate terminal column coefficient](src/protocol/opening.rs#L773)
- **Reading the Lookup address is also shared between the partitions in BitZ projection.** Repacking reads addresses once within the same group and distributes them into multiple sections. Since the row dimension projection is for each slot, separate delimiters of the same address column are decoded separately. If you collect the divisions in the same group, read each address, and draw the coefficient table for each division, you can read the address from six times to once, for example, as long as all six divisions of SiLU are in the same group. Items that cross groups are handled separately. The proportion and time of applicable placements have not been measured. [Repack](src/protocol/opening.rs#L320) · [Lookup projection](src/protocol/opening.rs#L626)

#### Things discovered through BitZ group processing

- **File path repacking and row dimension projection can share decoding.** Currently, when regenerating each group, a bit string for commit is created from the compressed record, and the compressed record is also retained. After that, we once again decode the records held by the projection in the line Sumcheck. The requirements and mixing factors are obtained from the model proof after the first commit. Because we can obtain the mixing coefficients in the same order from the aggregation transcript before repacking, we can create both bit string and row partial sums when reading the original values. Check the match of the regenerated route before proceeding with the line Sumcheck. The first commit and second recommitment remain, but the second processing can share the decoding of the original value and release the compressed record of the range proof record by record. The effect of existing serial processing has not been measured. [Keep compression records](src/protocol/opening.rs#L286) · [Generate mixing coefficients](src/protocol/opening.rs#L727) · [Repack and row Sumcheck order](src/protocol/opening.rs#L897)
- **Reduces the number of times padding is processed on a cell-by-cell basis while preserving bit alignment.** In range proof, even if the row width is increased from 3,072 to 4,096, the padding for 1,024 columns is assembled cell by cell each time, and projection also handles it repeatedly. If all consecutive sections corresponding to 128 rows of bit words are padding, each plane can be written as a word with zero or all bits set. In projection, the contribution of the corresponding interval can be treated as a constant. In the target record of Qwen3-0.6B, 25% of the cells after padding corresponds to this difference in width. This is a different effect from reducing the bit array capacity and reducing the number of groups. [Padding value](src/protocol/opening.rs#L264) · [Bit word assembly](src/protocol/opening.rs#L368)
- **The same cell loop as normal runs for compressed recording with a value width of 0 bits.** If all elements of the record are equal, the compressed format will not have the difference bits, but repacking and projection will decode the difference in each cell and add the reference value. Continuous sections of real cells can be treated as constant values. Treated separately from padding values. The number of applicable records has not yet been counted. [Compression width selection](src/protocol/opening.rs#L456) · [Integer decoding](src/protocol/storage.rs#L68)
- **Even for the same column evaluation point, read and write column coefficient output for each plane.** In the range proof that continues to be a power of 2, the weights are written in the working array for 256 columns, and each time the plane advances, they are doubled and written back. The processing that contributes to each column coefficient on the arrangement remains. The above-mentioned idea of adding the coefficients of the same slot/same column evaluation point first will be considered before the idea of reducing this inner doubling. The current normal upper bound group has a maximum of 524,288 columns with 512 rows, and the column coefficient array alone is 8 MiB. Even if the group only partially uses the array, pass the exact array to BitZ. [Normal group upper bound](src/protocol/opening.rs#L30) · [Write back column coefficients](src/protocol/opening.rs#L669)

#### Remaining arrays and computations inside World BitZ

The capacity here is assumed to be one group with a normal upper bound of 512 rows and 524,288 columns. The capacities of multiple items are not added together as concurrent peaks.

- **GKR maintains a 32 MiB fully transposed copy of the commit bit string.** Transposition is used to sequentially pull a 4-bit lookup table. Meanwhile, the original bit string survives for use in subsequent PCS. If you want to reduce memory, you can create only the necessary transposed tiles and reuse them, or write both locations directly when packing to avoid scanning the entire transpose. The former may recalculate the required tiles multiple times in subsequent rounds. The latter does not save the space of the array after transposition. If you simply remove the transpose, the GKR references will be scattered. [Where GKR transposes](vendor/world-bitz/gkr/src/lib.rs#L284) · [Original bit string lifetime](src/protocol/opening.rs#L900)
- **Sumcheck after GKR rewrites the column weights into a separate array of 8 MiB.** For a large group of 512 rows, when you collapse the rows, the remaining weight is the common row scalar times the column weight. The current implementation computes the product column by column and writes it to a new array. The first round sum is computed by borrowing the input column weights, and the common scalar is multiplied by the round coefficients together. By creating only half the length weights needed after the challenge, we can avoid redeploying the original 8 MiB and make the initial new allocation 4 MiB. The original column weights and witness column values remain. There is no need to change the proof message. [Route to collapse rows](vendor/world-bitz/post_gkr/src/projected.rs#L61) · [Unfolding weight array](vendor/world-bitz/post_gkr/src/bounded.rs#L129) · [Calculation of rounds](vendor/world-bitz/post_gkr/src/sumcheck.rs#L60)
- **In GKR's product tree, the top row that the proof generation side receives and discards is calculated.** The dependent `prover/src/reduce.rs` discards the top product of `grand_product` as `_last_value` and passes only the middle layer to GKR. If it is a generation-only path, construction can be finished as soon as the topmost child is saved. A typical upper bound group saves 524,288 column-by-column multiplications and 8 MiB of temporary output. The intermediate layers, messages sent and received, and calls that actually use the top layer values are maintained. [Construction of product tree](vendor/world-bitz/gkr/src/lib.rs#L875)
- **Recreate the same fixed base power table for each group.** In Atlas, all groups use the same origin and window width of 8. The dependent versions `BitZProver::new` and `BitZVerifier::new` each create a 64 KiB table determined only by the generation source, along with parameters for each shape. If there are 264 groups, the generation side and the verification side will each generate tables with approximately 1.08 million entries. If you have an API that allows you to share only tables, you only need to do it once. Another option is to share the entire setup with the same shape. The time is not measured, and the priority is lower than the array scan above. [Common generator](src/protocol/opening.rs#L177) · [Generator setup for each group](src/protocol/opening.rs#L911) · [Verifier setup](src/protocol/opening.rs#L999)

## Improvement candidates found from the rewritten code

Static estimate of `df3014114`. The numbers without conditions assume a total of 28 layers of Qwen3-0.6B, 256 tokens, and 14 bits of the decimal part. The capacity of an array is a separate indicator from the maximum RSS of the entire process, and reduction candidates may include the same array.

### Changes implemented

Calculation records are released layer by layer while proving in reverse order. The rounding remainder is stored in `u16` if it fits in 16 bits. The row statistics of Norm and the coefficients for each channel are kept in small arrays, and the final evaluation of the row statistics is reused. The weight of the evaluation point of the SiLU main implementation is divided and held, and the excess of the activation upper bound is recorded in the actual bit width.

Lookup histograms are aggregated in an array up to a maximum of 19 bits, and the weights of evaluation points are calculated on the spot from the divided table. In BitZ aggregation, the weight of the same column evaluation point is shared within the group, and Prover's one-hot sum projection is created directly from the sum of each row. Softmax's binary search is aborted when the upper bound is exceeded, and the two row sums after determination are determined while writing the addresses. Top-K processes multiple positions within a block with the same vocabulary scan and reuses the public upper bound for each model and the hidden state evaluation at the same point.

The generation time, verification time, and maximum RSS of the actual model for this batch change have not been measured.

In Lookups, Sumcheck on the public side is executed once for each table and shape as before. On the address side, the read is divided into 192 MiB based on the total number of columns expanded for the first time. When dividing, first bind each partial sum to a transcript, check the sum against the evaluation value on the public table, and then perform Sumcheck for each set. Even if a single read exceeds 192 MiB, it is treated as a set. The upper bound rule applies only to columns to be expanded. Partitioning involves computation of partial sums and an additional Sumcheck.

For Qwen3-0.6B, 2,048 tokens, by dividing the maximum 448 Attention tiles into 16 tiles each, it is estimated that the address string to be expanded will be approximately 5.25 GiB to approximately 192 MiB. Softmax implementation Main row statistics, evaluation point weights, effective cells and first column masks are also treated as compressed. It is estimated that the remaining 5 columns of all sizes after the first folding will be approximately 160 MiB. The configuration of the evaluation point passed from Softmax implementation main to QK is the same. All are the capacities of the relevant columns, and the maximum RSS and execution time of the entire process have not been measured.

###  Memory remaining between proof generation and verification

-  Even after completing the proof of reverse order, Lookup is entered with the calculation records of all layers. Lookup stores the required addresses with reference counts. Records can be consumed and released for each layer, or records can be released between proof and lookup in reverse order. The rounding results excluding QK and the remainder alone overlap approximately 1.09 GiB here. Since all layers are required when the forward pass is completed, it is not effective for the peak at that point. [proof of reverse order](src/models.rs#L417) · [rounding result](src/layers/linear.rs#L14)
- Flock returns a work buffer containing the BitZ commitment codeword to the in-process pool. The first codeword created from a 32 MiB bit array at commit time is 64 MiB. The pool upper bound is 24 buffers, which is 1.5 GiB if all are in the 64 MiB class. The actual remaining capacity has not been measured. If proof generation and verification continue in the same process, the RSS during verification may also contain pooled buffers. Contributions can be isolated by independent verification or comparisons that release the pool before entering verification. Releasing the pool increases buffer reallocation on the next proof. [Where Atlas creates commitment](src/protocol/opening.rs#L367) · [Flock buffer pool](https://github.com/succinctlabs/flock/blob/879072249e52b8b9054bf0c6a034cec20f8f6fc7/crates/flock-core/src/scratch.rs)
- During generation, codewords and Merkle trees for all groups are held concurrently, and then proof of the reverse order of the model is entered. If the RAM upper bound is tight due to large inputs, you can first bind all routes to the transcript, discard only the codewords and Merkle trees that exceed the capacity, and regenerate them by making sure that the same route is obtained just before the corresponding opening. Regeneration requires additional commitment calculation time. There is no need to re-run the forward pass of the model or the Sumcheck chain between layers. Pool capacity also needs to be controlled. [Commitment state maintained in Atlas](src/protocol/opening.rs#L378) · [Flock commitment state](https://github.com/succinctlabs/flock/blob/879072249e52b8b9054bf0c6a034cec20f8f6fc7/crates/flock-core/src/pcs/commit.rs#L146)
- During verification, World BitZ copies the Ligerito proof byte string to `Vec<u8>` for each group and then decodes it. By decoding directly from the original slice received, you can avoid copying one group during processing. If you want to shorten the period for retaining the byte strings of all groups, you need another change to input and output proof on a group basis. [Atlas verification](src/protocol/opening.rs#L407) · [World BitZ decoding](https://github.com/worldfnd/BitZ/blob/34addacd27d63b0929512bcc90fe95d256362b74/crates/pcs/src/ligerito.rs#L455)

### Array size and duplication

- The rounding remainder remains as `Vec<i32>` in the calculation record even after it is converted into a bit string for BitZ. The remainder of the 14-bit fractional part fits into `u16`. In rounding points other than QK, there are 20,480 elements for each layer and token, and it is estimated that changing only the retention format will reduce the number by about 280 MiB. Use a wide format for parts that cannot fit in 16 bits, such as QK. There is also a plan to directly evaluate the bit string and omit the remainder array entirely, but this increases the amount of readout operations. [ Generation and evaluation of remainder ](src/layers/linear.rs#L19)
- The MLP width of 3,072 extends to 4,096 above the proof. One cell of SiLU Lookup is divided into 6 sections of 3 bits each, and each section is recorded as 8-bit one-hot, so a total layer of 42 MiB bit array is used with only 1,024 padded columns. There is also padding in the range proof and projection remainder. You can either remove the known padding from the commit and add the public contribution during evaluation, or split the width into 2,048 columns and 1,024 columns and compose evaluation. The padding cell can contain the Lookup's fixed address or signed range offset, so we need to keep that contribution in the formula. The capacity that actually disappears after group rounding is not calculated. [Tensor padding](src/protocol/tensor.rs#L29) · [Lookup separation](src/protocol/lookup.rs#L94)
- Even with a symmetrical SiLU, differences that exceed the table range are recorded using a uniform 32 bits for each cell. Choose the width in the same way as the excess of Softmax, and if the difference is zero for all cells, you can omit the bit array. If all 28 layers are zero, the upper bound is 112 MiB including padding. The width for each actual input is not aggregated. Express the range of difference while maintaining the existing clamp inspection. [Activation range proof ](src/layers/mlp.rs#L42)
- With 2,048 tokens, the Softmax main implementation's Sumcheck calculates a field array of about 480 MiB after the first folding per head. By proceeding with Sumcheck on a tile-by-tile basis that is already used in a commit, you can narrow down the area to be expanded concurrently. Even when proving tiles independently, the partial sums found for each tile in the same row are combined into the overall row sum. [Softmax Sumcheck](src/layers/softmax.rs#L264)

### Points where the same value is calculated repeatedly

- BitZ's evaluation request uses the same evaluation point in multiple sections of the same Lookup. The current aggregation expands `weights(column)` on every request. Weight can be shared among requests with equal first half of evaluation points within the group. In the largest SiLU Lookup, the column weight is 128 KiB per request, so if 6 divisions of the same evaluation point are aligned in one group, it becomes 768 KiB to 128 KiB. In a Prover that generates a correct one-hot, the projection of the row dimension of the evaluation request, which calculates the sum of all planes, can also be calculated because the sum of each cell is 1. Verifier still checks its evaluation request against commits. [Lookup evaluation request](src/protocol/lookup.rs#L262) · [BitZ aggregation](src/protocol/opening.rs#L281)
- In public weight evaluation, sum of products is performed in the field for each element of `i32`. One idea is to accumulate the product using signed integers, find the width within which the accumulated value can fit from the upper bound of the dimension and weight, and take the remainder for each column or for each interval of a fixed size. Since it passes through the linear layer and Top-K, it targets both generation and verification. Conditions for the sum of products to be satisfied and processing for carry-over are required. [Public weight evaluation](src/protocol/tensor.rs#L91)
- When assembling the model, the same Softmax and SiLU public tables are hashed for 28 layers. By hashing the actual content once and importing the digest in each layer, the hash input for these two types of tables alone will be reduced by 108 MiB. Proof generation - The protocol domain is updated due to improvements in the model construction side that are not included in the verification measurement interval. [Model Digest](src/models.rs#L670)

### Caching, branch prediction, reading and writing

- **Lookup extracts all delimiters from an address once read.** Sumcheck, which associates addresses with evaluation, calls `Addresses::get` for each break. When dividing SiLU's 18-bit address into 6 sections of 3 bits each, the same cell is decoded up to 6 times for each section. In the round before expansion, the original address referenced by each collapsed cell is read only once, and the 6-separated value is calculated all at once. Decoding per address will be reduced from 6 times to 1 time. Even if the data is in cache, there is no need to repeat shifts and masks. [Read address](src/protocol/lookup.rs#L28) · [Read each delimiter](src/protocol/lookup.rs#L241)
- **Set the Lookup aggregation destination to a fixed-length array and omit all expansion of weights.** The current histogram traces `BTreeMap` for each cell, writes the weight of the evaluation point in an array, and then rereads it. For an 18-bit address, the aggregate array of 16-byte field elements is 4 MiB. You can subtract the subscript directly from the address, combine the divided weights in order, and add them on the spot. In the case of a total of 28 layers of SiLU and 256 tokens, it is calculated that the weight array alone can save about 448 MiB of writes and the same amount of reads. This is the amount of access to the array on the source, and the amount of DRAM transfer is not measured. Use sparse aggregations for tables with large and sparse address spaces. [Construction of histogram](src/protocol/lookup.rs#L193)
- **Sumcheck uses the folded values on the spot for the next round of aggregation.** Currently, we fold all the columns in the previous challenge and write them back, then reread the same values to find the round polynomial. For dense columns, the binary values needed for the next evaluation can be created from the original four intervals, aggregated on the fly, and then saved for the next round. Combining folding and aggregation reduces the number of full column scans in this part by one. The Lookup formula adds the products of each read, so it can process short continuous intervals in units of reads and add partial sums. A candidate that touches fewer concurrent cache lines than the current loop, which traverses all read columns cell by cell. [folding and round traversal](src/protocol/sumcheck.rs#L341) · [Lookup evaluation expression](src/protocol/lookup.rs#L253)
- **Norm and Softmax calculate values taken from the same cell together.** Norm calls `cell` with the same five columns separately and calculates the same intermediate value from the input, quotient, and row statistics. Softmax re-locates the same cell using the address, probability, and table value and decodes the address individually. It reads each cell once and returns the necessary values all at once, allowing continuous intervals to be processed in one go. Branches that do not change during processing, such as activation symmetry or tensor shape, can be chosen outside the cell loop. Padding and boundary determination can be left only at the edges of the interval. [Norm row](src/layers/norm.rs#L310) · [Softmax row](src/layers/softmax.rs#L297) · [Activation row](src/layers/mlp.rs#L172)
- **Reduce the number of bit-by-bit additions of dense bit words in BitZ's projection.** 128-bit words now add each bit that is set. For words that appear more than half the time, add to all 128 rows as a common denominator and subtract only the zero positions. The rows for each word are updated `min(number of set bits, number of zero bits)` times, and common terms are added once at the end. Sparse one-hot uses current traversal. If there are multiple evaluation requests in the same slot, the word is loaded once and used for projection of each request. The effect on branch prediction and total time has not been measured. [Scanning bit words](src/protocol/opening.rs#L309)
- **Omit duplication of BitZ array.** Currently, it is written to a bit array for each slot, and then the entire thing is copied to a continuous group array just before commit. If the final group can be packed directly from existing compact addresses and integer records to the destination, writing to the slot array and reading from the copy source becomes unnecessary. Since the compact original data is retained until the width is determined, the advantage of a design that additionally duplicates the original data is reduced. [Write by slot](src/protocol/opening.rs#L175) · [Copy to group](src/protocol/opening.rs#L367)

The amount of reads and writes saved is counted statically. The effects on cache misses, branch misses, and execution time are compared using the same input and number of threads in an environment where the corresponding counters can be used. If the omitted arrays or scans of candidates overlap, they are not combined.

###  Where the same data is reread with forward pass

- **Top-K shares vocabulary weights across multiple positions.** The outer loop for candidate selection is token position, which traverses the entire lexical weight matrix for each position. Qwen3-0.6B has a matrix of 593.5 MiB, which theoretically reads about 2.32 GiB for 4 positions. Even within the current block of 2 positions, 4 scans can be reduced to 2 scans by loading the vocabulary weight once and advancing the sum of products for 2 positions concurrently. Comparison order, rounding, and block division for proof can be maintained. The difference between actual DRAM read and time has not been measured. [Scanning by Top-K position](src/protocol/output.rs#L148)
- **Calculate the public upper bound of Top-K once for each model.** `Ranking::new` uses the total weight of the vocabulary and the public upper bound of the final norm to calculate the maximum value of the sum of products at each proof generation and verification. This result does not depend on the input token, target position, K, or block width. If you reuse the same model, you can retain the upper bound calculated the first time. Qwen3-0.6B saves 593.5 MiB of weight scans and about 156 million integer sum of products on each subsequent call. [Top-K public upper bound ](src/protocol/output.rs#L34)
- **Use the same weight for a small number of token rows in a linear layer.** `Linear::execute` scans the weight matrix from the beginning each time it creates an output for each token row. The weight of MLP gate and up of Qwen3-0.6B is 12 MiB each. If you sum of products the input rows and output columns into smaller blocks, you can use them for multiple tokens while keeping the weights in the cache. If all the sum of products fit into `i64` within the same block, width determination can also be removed from the inner loop. Use a wide sum of products for blocks that do not fit within the upper bound, and rounding is still done at the end of the sum of products. [Scanning linear layer](src/layers/linear.rs#L141)
- **Abort unnecessary table references in Softmax row search.** Currently, the table values of all elements are added each time a binary search is performed for row shifts. Since the values in the table are non-negative, there is no need to read the rest of the partial sums in search comparisons once they exceed the upper bound. The two exact row sums needed at the end are found in the same scan while writing the determined addresses. With all 28 layers and 256 tokens in Qwen3-0.6B, including the 18-bit search and the last two row sums, the code will have a maximum of about 295 million table references. The effect of early termination depends on the input distribution, and the final shift and rounding are the same. [Softmax line search](src/layers/softmax.rs#L193)
- **The probability of attention is expanded by one row and the value vector is read continuously.** Currently, we construct the head probability matrix once and repeatedly read the probability rows for each output channel of the transposed value vector. If we expand the probabilities line by line and update the sum of products in the output channel from successive vectors of values with the key positions on the outside, we can also avoid copying the transpose. With 2,048 tokens of Causal Attention, the temporary space goes from a probability matrix of about 8 MiB per head to one row of up to 8 KiB. The speed of reusing value vectors and sum of products depends on the block width. [Transpose of value vector and expansion of probability](src/layers/attention.rs#L248)

### Evaluations reusable by Top-K and normalization

1. **Share evaluation of Top-K public weights between position blocks.** If we divide the last four positions of Qwen3-0.6B into two positions each, just by following the Top-K proof chain, the generator and verifier each go around the 593.5 MiB vocabulary matrix twice. This is a separate traversal from candidate selection and public upper bound calculation. If column evaluation points are shared for each vocabulary block, public weight evaluation can be reused while having row evaluation points for each position block. Changes require soundness review, including order binding commitment and shared challenges. [Top-K public weight evaluation ](src/protocol/output.rs#L205)
2. **The hidden state of Top-K is evaluated twice at the same point.** `private()` on the proof side is called when writing the dot product in the proof message and when preparing the immediately following Sumcheck. If the generation side retains the first evaluation result and passes it to Sumcheck, the second scan can be omitted. [Top-K hidden state evaluation ](src/protocol/output.rs#L223)
3. **Norm row statistics can be collapsed as an array of row dimension.** The current general-purpose Sumcheck expands nine types of statistics that depend only on token rows in the channel direction during the first folding. At 256 tokens and a width of 1,024, these columns alone result in a temporary array of approximately 18 MiB. You can update statistics only when collapsing row variables, and use the same values when collapsing channel variables. [Norm row statistics column](src/layers/norm.rs#L330) · [General purpose column folding](src/protocol/sumcheck.rs#L381)
4. Obtain the terminal evaluation of **Norm's row statistics from the folded column.** Sumcheck folds the column of row statistics to the end, but does not extract the values, but recalculates the evaluation from the original data of each statistics and the weight of the evaluation point of the row. Including row statistics in the columns retrieved at the end eliminates the need to redeploy weights and rescan statistics. [Norm terminal evaluation](src/layers/norm.rs#L349)

All of these are estimates from the code, and the effects on execution time and maximum RSS have not been measured.

### Columns that can be collapsed without expanding to all cells

1. **Norm row statistics.** Update the row statistics array only when collapsing row variables, and use the same values when collapsing channel variables. Nine types of columns with a width of 256 tokens and a width of 1,024 and approximately 18 MiB after the first folding are approximately 18 KiB if the row dimension array alone is used. [Norm row statistics](src/layers/norm.rs#L330)
2. **Softmax causal mask.** Use `key <= query`. At the stage where the upper bits of the query have been folded, the product of the comparison result of the weight of the upper bits and the undefined lower bits, which both match, may be added to the total weight of the query side that is larger than the upper bits of the key. After collapsing all the bits of the query, we can collapse the one-dimensional array for each key. With 2,048 tokens, the mask sequence, which is approximately 32 MiB after the first folding, can be replaced by a one-dimensional weight table and comparison. If there is padding, it also reflects the actual valid lines. [Softmax valid cell](src/layers/softmax.rs#L297)
3. **Weight of Sumcheck evaluation point of SiLU main implementation.** The split evaluation used for Lookup aggregation is also used for `weights(&claim.point)` and `weights(p)` of SiLU main implementation. With 256 tokens of Qwen3-0.6B, 32 MiB is deployed in two columns per layer. To find the value of each cell from a small table, we look at both the memory reduction and the number of field multiplications. [SiLU main implementation evaluation point](src/layers/mlp.rs#L189) · [Split evaluation](src/protocol/sumcheck.rs#L303)
4. **BitZ one-hot sum.** In evaluation, which adds all the partition values of each cell, the sum of correctly generated one-hots is 1 for each partition. Therefore, the Prover can directly calculate the aggregate value of the row dimension from the logical valid rows and the weights of the evaluation points without rereading the bit words. The verifier checks evaluation requests that use committed bits. [one-hot sum evaluation request](src/protocol/lookup.rs#L274) · [Aggregation of row dimension of BitZ](src/protocol/opening.rs#L304)

The numerical value is a trial calculation of the array size. The effect on execution time and maximum RSS of the entire process has not been measured.

## What we learned from past comparisons

### Lookup address compression also reduced padded arrays

Comparison of the previous model main implementation with 1,024 tokens and 4 threads. Both tests were successfully verified using the same input and model output. The structure of the proof is different from the current route including Top-K.

| Method | BitZ bit array | Lookup | GKR | proof generation |
|---|---:|---:|---:|---:|
| Original one-hot | 512 MiB | 2.03 seconds | 41.36 seconds | 86.40 seconds |
| Change address to bit string | 512 MiB | 9.90 seconds | 39.96 seconds | 94.93 seconds |
| Change to bit string and divide the group into 256 + 128 MiB | 384 MiB | 9.64 seconds | 25.10 seconds | 79.42 seconds |

Simply changing the address to a bit string did not change the array size after padding, but added about 8 seconds to the process of connecting the address to the reference destination. In a comparison where the grouping was also changed, the number of sequences was reduced by 25%, and the overall proof generation was shortened by about 8%. In this comparison, compression and grouping were changed to concurrent, so the improvement cannot be attributed to one or the other.

The current implementation mainly stores Lookup addresses in one-hot format every 3 to 4 bits. For example, a 12-bit address requires 48 bits for 4-bit addresses, 24 bits for 2-bit addresses, and 12 bits for a bit string. When choosing a representation, compare the number of bits per address, group configuration after padding, and additional Sumcheck time. Lower the priority of uniform bit conversion of addresses. [Lookup implementation](src/protocol/lookup.rs) · [Group assignment](src/protocol/opening.rs)

### Shared evaluation-request scans already reduced aggregation time

In a comparison of four threads that paired evaluation requests that looked at the same bit array and processed them in one scan, the aggregation interval went from 4.46 seconds to 2.81 seconds, and the entire proof generation time went from 40.58 seconds to 39.52 seconds. Both bit arrays are 416 MiB. This is a comparison before the rewrite. The current code shares weights when the strings have the same evaluation point, and scans the bit string on every request. You can estimate the value of reapplying pairing by counting how many requests read the same bit array. [aggregation of evaluation request](src/protocol/opening.rs#L422)

### BitZ row count and field affect speed and proof size differently

A comparison of 1 layer, 1,024 tokens, and 4 threads, including the final RMSNorm and the last 1 position Top-K. Changed row count and field to concurrent in measurements before the current standard.

| BitZ row count | body | proof generation | verification | proof data |
|---:|---|---:|---:|---:|
| 128 | FP121 | 37.23 seconds | 6.05 seconds | 420.8 MiB |
| 512 | FP119 | 37.13 seconds | 2.74 seconds | 108.8 MiB |
| 2,048 | FP117 | 48.14 seconds | 1.95 seconds | 30.9 MiB |

512 rows reduced the verification time and proof data compared to line 128, while maintaining almost the same proof generation time in this comparison. While the amount of data for 2,048 rows was further reduced, both the model's reverse order proof and BitZ's evaluation process became longer. This comparison is a record of performance. Soundness evaluation on the Atlas side will be handled separately.

## Observations inherited from previous experiments

The values in this section are for looking at differences within the same comparison. Since the measurement route, code, and proof output are different, the number of seconds is not added or subtracted from the criteria including Top-K at the beginning.

### Effects of separating groups and working areas within groups

There is a comparison of the previous 1,024-token, 4-thread model main implementation **with the original one-hot** divided into groups. Both are 458.629 MiB before padding. For a single 512 MiB, proof 85.87 seconds, GKR 40.80 seconds, peak 4.83 GiB. At 256 + 128 + 64 + 16 MiB, the proof was 71.85 seconds, the GKR was 27.14 seconds, and the peak was 4.07 GiB. Lookup is 2.01 seconds and 2.07 seconds. On the other hand, in the two configurations where only some Lookups were made into bit strings, the array after padding was reduced to 400/416 MiB, but the proof was 76.73/75.98 seconds, and the Lookup was 8.35/7.25 seconds, which was slower than the one-hot split. **Before changing the expression of the address, it was effective just to fill in the current one-hot** Comparison.

In another comparison of 512 rows, we matched 458.629 MiB before padding and 464 MiB after padding, changing only the shape of the groups.

| Group configuration | proof generation | GKR | Verification | Peak memory |
|---|---:|---:|---:|---:|
| 128 MiB×3, 64 MiB, 16 MiB | 68.92 seconds | 24.05 seconds | 1.70 seconds | 3.91 GiB |
| 64 MiB×7, 16 MiB | 63.38 seconds | 18.58 seconds | 1.66 seconds | 4.14 GiB |
| 32 MiB×14, 16 MiB | 59.24 seconds | 14.89 seconds | 1.71 seconds | 4.10 GiB |

With the same configuration of 64 MiB x 7 + 16 MiB, the measurement result was 59.19 seconds, GKR 14.77 seconds, and peak time of 4.31 GiB when the working area on the evaluation proof side was expanded. Instead of returning at about the same time as the 32 MiB-centric configuration, the peak was higher. The 1,024-token configuration with only 16 MiB or less could not be accommodated by allocation without dividing the slots, as the maximum slot at the time was 32 MiB. For 512 tokens, the 16/32 MiB center is close at 25.44/25.65 seconds, and the 64 MiB center is 26.95 seconds. **Even with the same total number of bits, the time varies depending on the maximum group size and work area, and the advantage of dividing into smaller groups also depends on the input size.**

### Internal improvements to BitZ save time and RAM while keeping the same proof data

In the previous model main implementation comparison, we compared the original implementation of World BitZ with a patch that included GKR processing from compressed bits and subsequent evaluation processing. Both had 4 threads, both formulas with the same input were successfully verified, and the number of bytes of PCS proof data was the same.

| Input | proof generation original → patch | GKR original → patch | peak memory original → patch |
|---|---:|---:|---:|
| 512 tokens | 29.65→20.92 seconds | 8.96→6.30 seconds | 8.11→3.34 GiB |
| 1,024 tokens | 72.19→49.79 seconds | 20.52→14.67 seconds | 8.98→4.15 GiB |

This improvement is included in the systems currently in use (`21142043c`, `c7033eac6`, `032fd5fe3`, `ffb08a808`). This will be the standard for future comparisons. Changes with larger lookup tables in GKR leaves were not adopted after comparison (`ffb08a808`). Also, regarding an alternative plan that saves memory by not saving the latter half of the leaves, the implementation comment states that it is 7.5 to 12% slower. When comparing additional workspaces and reduced recalculations, record both times and peaks for the same group configuration. [GKR implementation](vendor/world-bitz/gkr/src/lib.rs)

###  For projection and attention, the calculation before proof was also heavy.

- We compared the previous implementation of projection with 4 threads and 1,024 tokens. Proof generation is 59.34 seconds for the reference implementation, 49.87 seconds for i64 sum of products after confirming that the integers fit, and 49.04 seconds for the method that adds projection aggregation. Regardless of the method, GKR was about 15 seconds, and the difference was mainly before calling BitZ. Even with 512 tokens, it was 24.74 → 19.74 → 19.68 seconds. There is little basis for estimating that projection aggregation alone will cause a large reduction. The commits containing the existing fast projections are `1c9c3469f` and `7dc55f4cb`.
- When we separately investigated the forward pass of the 2,048-token first layer, we found that while obtaining the same record digest, the layer time excluding measurement scanning was shortened from 30.05 seconds to 8.65 seconds. Among them, the sum of products (AV) of the weighted value of Attention is 11.27 seconds to 0.99 seconds. This is a forward pass measurement and is distinct from the overall proof improvement. See the section below for a priori exclusions for each group of Attention measured separately.
- In the previous 4-thread measurement of the same model main implementation, proof 17.64 → 41.90 seconds with 512 → 1,024 tokens, GKR 5.67 → 13.19 seconds, array 194 → 464 MiB after padding with BitZ. Be careful when making predictions based solely on the number of tokens. The number of combinations referred to by causal attention increases quadratically with respect to the number of tokens, and there are also steps due to padding. From measurements at these two points, the contributions of both cannot be separated.
- Currently, tiles are used for causal attention, and some parts of Softmax are placed according to the input. If you just want to check the number of occupied cells and the value width, forward pass is sufficient. When using a threshold, check multiple input sequences and models, and compare proof times after narrowing down the candidates. [Causal Attention](src/layers/attention.rs) · [Softmax](src/layers/softmax.rs)

### Attention contained no groups that could be skipped before computation

The first layer of 2,048 tokens examined a group of consecutive keys for each query. "Investigation range" is the percentage of cells that can be investigated because the entire group falls within the causal mask. "After score calculation" is the percentage of cells that belong to the group in which the Softmax weight and the current and previous table sums are all zero, using the already calculated QK score and row shift. "Exclude by upper bound" is the percentage of cells that use the same row shift and can show the same condition only by upper bound based on Q/K. All denominators are the total number of cells in the causal mask.

| Number of keys in a group | Survey scope | Can be excluded after score calculation | Can be excluded with upper bound | Survey aggregation time |
|---:|---:|---:|---:|---:|
| 16 | 99.268% | 9.446% | 0% | 0.851 seconds |
| 32 | 98.487% | 6.482% | 0% | 0.439 seconds |
| 64 | 96.925% | 4.075% | 0% | 0.238 seconds |
| 128 | 93.802% | 2.634% | 0% | 0.132 seconds |

 For upper bound, I tried using the minimum and maximum of each coordinate of the key, and the L1 or L2 distance from the center. None of the groups passed. 99.268% is within the surveyed range. The proposal to preliminarily exclude consecutive groups of fixed size under this condition has no evidence of speed improvement. The row shift is also an investigation using pre-calculated values, and is not a result of measurement by implementing proof.

### Even if the number of threads was increased, the growth rate for each process was different.

Using the same model main implementation with 1,024 tokens as before, when we changed the method of pairing evaluation requests from 4 to 11 threads, proof generation was 39.52 → 29.30 seconds (approximately 1.35 times faster), GKR was 11.81 → 6.86 seconds, and Lookup was 2.44 → 1.44 seconds. On the other hand, the measurement interval corresponding to aggregation of BitZ's evaluation request was 2.81 → 2.79 seconds, and commitment generation was 3.91 → 3.75 seconds. Both bit arrays are 416 MiB. Increasing the number of threads on the same machine will help GKR, but it cannot be estimated that aggregation and commitment generation will become faster by the same factor. The standard for comparison remains 4 threads.

###  Recalculation for each layer did not result in the expected decrease in peak RAM

Using Qwen3-0.6B's first 2 layers of real model weights, 64 tokens, and 4 threads, we compared a route that performs proof all at once and a route that regenerates records for each layer and performs evaluation proof. The former took 9.22 seconds, bit array 72 MiB, peak 2.975 GiB. The latter took 11.56 seconds, 96 MiB, and peaked at 2.977 GiB. Both tests were successful with the same output. In this case, there were more recalculations and more BitZ arrays, but the machine peaks were about the same. Since the results are for 64 tokens and 2 layers, the peak RAM for long inputs cannot be determined from this alone. The current model main implementation is a method of proving all at once. [Proof entry](src/models.rs)

### The logits of the entire vocabulary and the Top-K in the last 1 position are separate loads

For the total logits configuration measured on the previous Akita path, with 2,048 positions for a vocabulary of 151,936, after padding to a power of 2 it becomes 536,870,912 cells. In this old measurement, it took about 569 seconds from the start of forward pass to the start of verification, of which the period from the start of evaluation proof to the start of verification was about 379 seconds. The recommitment included in that interval is about 106 seconds, the folding at the evaluation point is about 90 seconds, and the Akita main implementation process is about 159 seconds. Approximately 379 seconds includes other preparation processes. This is an observation of the Akita configuration targeting all previous logits, and is not a value that can be directly compared with the current BitZ.

Current Top-K measurement targets only the last position and compares all vocabulary to prove the top 8 candidates. The increment added on top of the first layer along with the final RMSNorm is approximately 2.88 seconds. We do not add the cost of logits of all previous positions to the current Top-K, nor do we multiply this increment by a number of layers. If you want to prove Top-K at each position, estimate separately. [Top-K implementation](src/protocol/output.rs)

### Just reducing fixed point digits didn't cross the padding bounds at the time

In previous layout research using forward pass, the fractional part was 14 → 12 → 10 bits, and the required amount before padding for all layers was reduced to approximately 108 → 104 → 96 Gbit. On the other hand, after padding at that time, it was 128 Gibit for all three conditions. Even in the first layer, it was 4 Gibit after padding for all three conditions. We have not recalculated based on the current grouping. Again, the effect of changing the number of digits needs to be seen in terms of the actual size after padding.

6 small-scale comparisons using actual prompts. BF16, decimal part 14/12/10 bits, answered the same three questions correctly and answered the other three questions incorrectly. The fact that no difference in accuracy was observed in this sample is an observation, and is insufficient to judge that the accuracy is equivalent. The impact is different between changing the fixed-point digits and reducing the proof range while keeping the same calculation.

In another short comparison, we fixed Qwen3-0.6B's 1st layer and 4 input tokens (token ID is `17 42 23 61`), and changed the Top-K target from the last 1 position to all 4 positions. With 4 threads, K=8, and blocks of up to 4 lines x 16,384 vocabulary, proof generation is 1.832183 → 3.217216 seconds, and verification is 1.331147 → 2.414957 seconds. Both matched candidates calculated directly from all logits. Proof generation increased by about 1.39 seconds at the additional 3 positions, but this is a comparison of short inputs with the old build. Total 28 layers, Ratio of multiple positions Top-K in practical length has not been measured.

## Investigation of the range of proof that can be omitted with BitZ

BitZ proofs the bitness of each committed element. Atlas' range proof creates an evaluation request that connects a weighted sum of bits to the value of an operation. This indicates the range of integers. In Lookup, there is no reproof of bitness, and it is shown in the evaluation request that the sum of each one-hot section is 1. The possibility that multiple values become 1 cannot be eliminated by bitness alone. [Range proof evaluation request](src/protocol/range.rs) · [Lookup evaluation request](src/protocol/lookup.rs)

### Softmax row shift overlap

Softmax records row shifts in regular row data as signed 34 bits. `ClipPlan::Narrow`, which selects a narrow range without clipping, records the same shift in a separate signed 31-bit frame. Atlas connects both to the same value at the evaluation point in the same row.

For narrow paths, a range of 31 bits implies a range of 34 bits. If you replace the normal row data shift field with 31 bits and omit the separate frame, you can prove the two line data other than the shift as before. 34 bits of wide path is required. If all 16 heads choose the narrow path with 1,024 tokens of Qwen3-0.6B, the upper bound of the reduction is `34 × 1,024 × 16 / 8 = 68 KiB/layer` before padding. The scale is different from the reduction by attention score. [Recording and verification](src/layers/softmax.rs)

### Real weights allow a narrower RMSNorm output bound

For each element, RMSNorm converts the normalization quotient `z`, the final output `y`, the difference between the division remainder and the remainder to the upper bound, and the rounding remainder `r` after multiplying by the public weight into a bit string. The final equation using public weight `gain` and bias `bias` is `gain × z = scale × (y - bias) + r`. The current `y` is uniformly signed 32 bits. [RMSNorm range and equation](src/layers/norm.rs)

Below is the upper bound calculated only from the signed range of `z` that the current code proves by quantizing the real model weightss of all 28 layers of Qwen3-0.6B using 14 bits of fractional part. The corresponding RMSNorm of Qwen3 is unbiased. `abs(z) ≤ 2^(b-1)` if the quotient is signed `b` bits. Since the rounding equation holds as an integer and `0 ≤ r < 16,384`, the conservative absolute value upper bound of the output is `ceil(2^(b-1) × max(abs(gain)) / 16,384)`. The current `quotient_bound(...).ilog2() + 2` was used for the quotient width.

| RMSNorm | Number of weight tensors compared | Width of the quotient | Maximum absolute weight after quantization | Absolute value of the output upper bound | Signed width that can represent the output |
|---|---:|---:|---:|---:|---:|
| Before Attention and before MLP for each layer | 56 | 21 | 3,145,728 | 201,326,592 | 29 bit |
| Q/K of each layer | 56 | 19 | 1,581,056 | 25,296,896 | 26 bit |
| Final RMSNorm | 1 | 21 | 250,880 | 16,056,320 | 25 bit |

With 1,024 tokens, layer's RMSNorm has a width of 1,024 in 2 places, and Q/K's RMSNorm has a head width of 128 in 24 places. If the output is changed from 32 to 29 bits and from 32 to 26 bits, the output will be reduced by `1,024 × (2 × 1,024 × 3 + 24 × 128 × 6) / 8 = 3 MiB/layer` before padding. One final RMSNorm is required separately. The number and speed of groups disappearing after padding have not been measured.

The entire output bit string is 20 MiB in 1 layer, but this is the amount when the entire bit string is replaced. By simply removing the range of `y` in the equation on the current field, we can create a field element of `y` that corresponds to the remainder within any range. To avoid committing the output, we need a proof that makes integer rounding unique, for example by explicitly linking the lower bits of the actual product to the remainder. One condition is that remainder is a bit string, and another condition is that remainder must match the lower bits of the product.

## Padding and range that can be removed using existing input conditions

Extending causal attention to arbitrary length is a proposal to move inputs that are not powers of 2 from square paths to tile paths. At 1,279 positions, there is an arrangement where the score side's 4,194,304 cells can be reduced to 860,160 cells in tiles of 64 positions. The number of causal cells required is 818,560. All values are layout calculations. **The 1,024 and 2,048 tokens used so far already use the tile route, so they do not count towards speeding up the existing measurement.** [Route selection](src/layers/attention.rs)

### Set MLP padding to public zero

Qwen3-0.6B's MLP intermediate width of 3,072 is expanded to a width of 4,096 when committing the rounded output and remainder. Each cell has 32 bits of output and 14 bits of remainder in three places: gate projection, up projection, and element product. At position 1,024, the amount used for the non-existent column is `3 × 1,024 × (4,096 - 3,072) × 46 / 8 = 17.25 MiB/layer` after padding and before grouping.

Record the valid 3,072 columns in a range of 2,048 and 1,024 columns, and connect the remaining columns to the original evaluation point as public zeros. Current rounding implementations divide the width into powers of 2 ranges when proving only the remainder and not needing to prove the range of the output. A proposal to apply this method to both output and remainder. Additional evaluation requests and the number of BitZ groups that actually disappear have not been measured. [Range assignment and reverse order proof](src/layers/linear.rs)

### Select the width of the integer to prove according to the trace value

Preserves the model's 14-bit fractional part and rounding definitions. Based on the range obtained by tracing, select the bit width required for rounding output and RMSNorm remainder in tensor units. Expose the allowable width using the current value as upper bound, and configure the same arrangement for Prover and Verifier. The correctness of the declared width is guaranteed by an existing range proof that connects the actual computed value to the bit string of that width. The fact that a narrow range can be declared is not in itself a basis for the correctness of the calculated value. The width will be made public. Increasing the number of small sections makes it easier to reduce the width, but this comes with an increase in evaluation requests and padding.

- **MLP rounded output.** The valid output of gate, up, element product, and down is 1,024 positions for a total of 10,485,760 elements. If it were narrowed from 32 bits to 24 bits, it would reduce by an additional 10 MiB/layer after removing padding. The 14 bits of the rounding remainder are retained.
- **The remainder of the RMSNorm division.** The difference between remainder `r` and upper bound `gap` is recorded in 33 bits each. Since non-negativity and `r + gap = dev - 1` are proofed as they are, the rounding conditions do not change even if the widths of both are reduced. If the actual maximum value of `dev - 1` falls within 20 bits, it will reduce by 16.25 MiB/layer with 2 locations with a width of 1,024 and 24 locations for Q/K with a width of 128. This condition is an assumption, not a measurement. [RMSNorm integer relationship](src/layers/norm.rs)

First, obtain the required width from the trace of the same token string as the actual weight, and compare the amount of bits after padding with the current placement logic. Speed can be expected if the reduction in width leads to a reduction in the actual number of groups/capacity, and the benefit outweighs the cost of width selection and additional evaluation requests. Improvement in proof time has not been measured at this time.

## Next candidate and rationale

| Candidate | Grounds and remaining judgment |
|---|---|
| Reduce the range proof of rounded output | Where the output is verified, it now has both a signed 32-bit and a rounded remainder. Look for places where a narrow range can be derived from public weights, proven inputs, and the upper bound as an integer of sum of products. If the range proof on the output side is omitted, it is necessary that the rounding equation and the equation as an integer in the remainder range follow, and that it is possible to eliminate alternative solutions that cross the modulus of the field. The candidate width of RMSNorm for Qwen3-0.6B is recorded in the above section. The number of groups that can actually be erased after padding has not yet been calculated. [Rounding implementation](src/layers/linear.rs) |
| Preserve some of GKR's folding results | For large groups of low-memory paths, recompute values from compressed data in the first round. The values used in the next round are retained only for the group being processed, reducing recalculation within the RAM upper bound. The time and RAM for this change have not been measured. [GKR low memory path](vendor/world-bitz/gkr/src/bounded.rs) |
| Further summarizing BitZ evaluation requests | For requests that share the same bit array and evaluation point in the same row, column weights can be added first. Requests with different row evaluation points can share reads from the same array while keeping their weights separate. Evaluation is performed excluding the improvements obtained by existing pairings and those that overlap. [Aggregation implementation](src/protocol/opening.rs) |
| Center the aggregation of large Lookups on arrays | In large tables, update `BTreeMap` for each reference element. A proposal to divide into sections by address and aggregate only the referenced sections as continuous areas. The time taken to update the tree with the current Top-K included route has not been measured. [Lookup aggregation](src/protocol/lookup.rs) |
| Sharing input reading with projection Sumcheck | Q, K, V and MLP gate/up projections read the same input. A plan to read the input tiles once and create multiple partial sums while maintaining the evaluation point. Works when separate input scans remain in the kernel after aggregation of existing projections. [Linear operation implementation](src/layers/linear.rs) |

The priority is to **reduce the groups after padding by reviewing the range proof** and **to reduce the remaining GKR recalculation within the RAM upper bound**. The comparison is based on 4 threads, maintains the Sumcheck chain between layers, and includes the final RMSNorm and the last 1 position Top-K. In addition to prove time, record the sequence breakdown after padding, verification time, proof data, and peak RAM.

## Ideas to consider from FlashProve

See Anthropic's public code (`9e2bdd8ff5bf9c62f18263d7dac189b0400b260c`) and technical report. FlashProve directly proofs fixed-point models. In the publicly measured Llama 4 Maverick, 1,024 tokens, and 1 H100, the next token proof for a single request is 58.8 seconds. If you put together 24 requests, it will take about 221-226 seconds, and 111.23 tokens per second is the prefill for the entire batch. The average proof size is 18.78 MB. The public measurement has a configuration in which quantized weights are placed in RAM and sent to the GPU, and the model, hardware, and proving conditions are different from Atlas' Qwen3-0.6B on the Mac and Top-8 in the 4th position. [Performance data](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/guide/performance.md) · [Technical report](https://assets.claude.com/a492b1fea80e6dcfe4e908ed77bd44961f8c02c2.pdf)

- **Prove the range of matrices together.** FlashProve's smallness test takes a random signed sum of columns after a commit and checks the numbers in that sum with Lookup. A design that guarantees that each cell has an upper bound that is looser than the sum of the tests. In the part where multiple small integers are packed into field elements, there is a separate process that connects the necessary linear evaluation with the original value. If you want to bring it to Atlas, the first target is an intermediate value that only needs a wide range to eliminate the modulus of the calculation. The strict conditions necessary for rounding remainder, Top-K difference, non-negativity, etc. are maintained. The amount to be compared includes not only the number of groups of BitZ that will disappear, but also the commit, evaluation request, and Lookup of the integer matrix required to replace it. In the current FP119, the loose guarantee width eliminates modulus crossing of each operation, and the rejection probability and soundness of the proof are evaluated separately. [Range checking code](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/verifier/src/vf_smallness_test.h) · [Atlas rounding](src/layers/linear.rs#L111)
- **Process short-lived witnesses as a group of layers.** FlashProve commits the intermediate value for each interval, reduces the evaluation, and leaves the necessary value and shortened commitment for the next interval. Atlas starts reverse order after having compressed traces of all layers, and also has Lookup addresses up to the last aggregation. If you want to try it out on a small scale in Atlas, compare the idea of regenerating the trace only from the residuals of the interval boundaries while maintaining the Sumcheck chain between layers, and the idea of expanding compressed addresses only for the necessary intervals. Reducing the Lookup batch generates an additional Sumcheck, so it is distinguished from the idea of delaying witness reading. In the previous all-layer measurement, the early part of reverse order peaked at 5.71 GiB, and the second half of BitZ was 3.75 GiB on the sample. [FlashProve interval processing] (https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/protocol.md#the-proof-for-a-request) · [Atlas trace] (src/models.rs#L485)
- **Do not reread the same array in Fold and next round sum.** GPU token sumcheck uses the folded value from the previous challenge on the fly for the next round sum. Where the remainder is small, combine multiple rounds, including challenge generation, into a single GPU launch. In Atlas, input can be processed in consecutive sections using Attention and Lookup Sumcheck, which have many dense columns. In this actual measurement, the BitZ row Sumcheck on the Atlas side is 1.05 seconds, so the priority is reverse order proof and Lookup. With GPU, the transfer from coefficient generation to challenge and folding can be suppressed compared to transferring only Commit/PCS. [Token Sumcheck implementation](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/hiding/token_sumcheck.cuh#L148-L209) · [Atlas's Sumcheck](src/protocol/sumcheck.rs)
- **Proposal to change the rounding position of Attention.** FlashProve sums V with the weights obtained from the integer index table, then divides by the sum of the row weights. Atlas calculates the fixed-point probability from the table and then multiplies it by V. In the FlashProve format, the probability work array can be omitted and the remainder check can be moved to the division on the output side, but since the rounding order changes, there is no guarantee that it will be the same as the integer output of the current Qwen3. It is not treated as a change that just proves a fixed model. [FlashProve Attention](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md) · [Atlas probability and V sum of products](src/layers/attention.rs#L335)
- **When reducing the proof size, include PCS in the comparison.** FlashProve folds the linear evaluation requirements and performs a proximity check on the shortened codewords. The published value of 18.78 MB includes the proof method. At 2.16 GiB of the current Atlas, the portion where BitZ sends folding values for each column is large. The effect of narrowing the scope and the effect of reducing the evaluation proof while keeping the same amount of data are estimated separately. In FlashProve, batching multiple requests is mainly effective in increasing throughput by sharing requests for secret weights. It is not prioritized as a candidate to improve the latency of one item in Atlas of public weights. [Proximity check and batch](https://assets.claude.com/a492b1fea80e6dcfe4e908ed77bd44961f8c02c2.pdf)

### Additional findings from FlashProve implementation

- **Also assign multiple product terms to parallel in the same token position.** `k_tsc_sum` assigns the token position to x on the GPU grid and the product term to y. In the second half, we synchronize the round boundaries within one kernel and calculate the previous fold and the next partial sum together. Atlas' `Fold::prove_round` finishes `bind` column by column, then scans the range of positions in parallel. If you try it for the first time, create a binary value from 4 sections of a dense column as a challenge, then store the folding value for each tile and do the aggregation for the next round in the same loop. When reading lookups with uniform shapes, the work can be divided not only by position but also by product terms. Do not prematurely expand existing compressed lookup columns or split equal weights into dense arrays. [FlashProve kernel](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/hiding/token_sumcheck.cuh#L51-L74) · [Atlas round](src/protocol/sumcheck.rs#L518)
- **The first half of Lookup is used for multiple outputs where the compressed address is read.** FlashProve's range Lookup reads the 16-bit key as is, instead of expanding all the leaf values and calculating them, and reduces the required sum of products to a small integer partial product in the initial round. Atlas uses Sumcheck on the address side to repeatedly read and shift the same address at each Lookup break. It is easier to decode the original address once in each tile and feed it to the totals for all breaks and rounds. BitZ's GKR already aggregates leaves by bit pattern. So, the next part to look at is the path to fill in four arrays and then read back even if you have prepared a table for each pattern. A tile with 4096 elements is 256 KiB for 4 arrays. Although the work area can be reduced by bringing the generation and sum of products closer together in units of small sections, the effect can be reversed if the number of rereads of the compressed input increases. FlashProve's integer Tensor Core kernel uses Goldilocks-like operations and requires a separate implementation to transfer to Atlas' FP119 or BitZ's binary field. [FlashProve Lookup initial round](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/hiding/forest_fused_first.cuh) · [Atlas Lookup](src/protocol/lookup.rs#L284) · [BitZ working array](vendor/world-bitz/gkr/src/bounded.rs#L218)
- **Lookup aggregation destination is not shared among parallel workers and is added at the end.** FlashProve's 16-bit keys are aggregated for each GPU block, and partial aggregations are integrated. Some configurations process the key range in half and read it twice in order to fit it into shared memory. The weighted histogram on Atlas' public front side has serial read loops, totaling 4 MiB for an 18-bit table. By dividing some reads into 2 to 4 aggregates, field additions can be parallelized without using a shared destination, unlike integer counters. For 4 aggregations, the total weight array is 16 MiB. For larger tables, compare the idea of rereading the same number of items and the idea of having temporary areas divided by keys. The most recent measurement of 62.83 seconds is for the entire Lookup, and the time for just this aggregation has not been measured. [FlashProve histogram](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/hiding/count_keys16.cuh#L17-L24) · [Atlas weighted aggregation](src/protocol/lookup.rs#L178)
- **Lots of preparation and heavy calculations.** FlashProve fires an event when the previous weight is last read and flows the next weight into the freed buffer. The transfer method is also switched for each processing section to match the behavior of the actual machine, where large transfers make small transfers wait. In Atlas, after passing the evaluation request obtained from the row Sumcheck of a certain group to World BitZ, the proof byte of World BitZ of that group does not enter the outer Atlas transcript. Therefore, while World BitZ proofs group i, we can consider a configuration that maintains the outer transcript order and proceeds to repack and evaluation aggregation of group i+1. The transcript and route matching for each PCS and the order of output to the proof file will be maintained. Limit the number of preceding groups to one, and compare the PCS status, work area overlap, and Rayon thread contention. Current measurements for all layers show repacking and projection time of 76.52 seconds, and World BitZ opening time of 204.53 seconds. This is the upper bound of the overlapped time, but the difference between the current number of cores and concurrent execution has not been measured. [FlashProve weight transfer](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/prover/weight_stream.cuh#L1088-L1128) · [Atlas group processing](src/protocol/opening.rs#L1027)
- **For causal attention, we evaluate the number of cells and the ease of aligning GPU work separately.** FlashProve separates diagonal tiles and combines long and short tile rows into a uniform rectangle. The Atlas is cut into rectangles with 64 rows of diagonal tiles and powers of 2. With 1,024 positions and 64 positions width, the current 64 x 64 geometry of Atlas is equivalent to 136 tiles. The FlashProve type rectangle has 16 diagonals and 128 rectangles, which corresponds to 144 slots, and 8 slots are empty. Before changing the proof arrangement in Atlas, if you group only the execution order on the GPU side into tiles of the same size, you can examine the effect of allocating uniform work with the current proof and bit arrangement. [FlashProve tile placement](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/attn/forward.cuh#L83-L102) · [Atlas causal tile](src/layers/softmax.rs#L46)

### Things left out in FlashProve's proof design

- **Remove rounding remainder from independent witness.** If the sum of products is A, the rounded quotient is Q, and the right shift amount is k, the condition for correct rounding is that A + 2^(k−1) − 2^k Q falls into [0, 2^k). FlashProve uses this expression as a Lookup key. If k ≤ 16, the key is multiplied by 2^(16−k) and checked against the public 16-bit table, so there is no need to commit the remainder array separately. If the shift is large, only the upper part of the remainder is recorded, leaving the lower 16 bits in the formula. It is necessary that the multiplication result and the quotient are tied to the same key and that they do not cross moduli of field. [Rounding witness](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L333-L339) · [Lookup key expression](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L531-L546)
- **Restore another intermediate tensor from the value you already proof.** Attention output projection and MLP down projection use the output after rounding as the difference between the updated and before updated residuals. Also, the element product SiLU(gate) × up of the gated MLP is not committed as an independent tensor, but is connected to the down projection input after checking the product. The former can be evaluated as a linear difference, and the latter has an additional Sumcheck to check the product relationship. [Gate and down projection](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L309-L316) · [Formula that expresses the projection output as the difference in residuals](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L531-L552)
- **Reduce Lookups from different public tables to a common token evaluation point.** Put calls such as range, clamp, SiLU, etc. into one product test, while randomizing the table by call number. The key evaluation points of each call do not all have the same coordinates, but share the coordinates corresponding to the token position. Therefore, multiple matrix products included in Lookup keys can be contracted using the same token evaluation point and sent to one inner product Sumcheck. The effect on speed is determined not only by the number of times Lookups are compiled, but also by the evaluation that can be shared afterwards. [Coordinates shared by each Lookup call](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L149-L164) · [Formula to combine into one dot product](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L651-L669)
- **Do not expand the product on the front side by the number of key occurrences.** Record the number of occurrences of each row in the public table as a binary number. For a tree that uses the jth bit, multiply by only the factor of the row where that bit stands, then raise the root to the 2^j power and return it. Instead of having an array according to the total number of keys, the front side has a structure according to the row count of the table and the bit width of the number of occurrences. It works when the public table is small and the same value appears many times. The bitness of the product and number of occurrences on the key side remains to be checked. [Definition of front product](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L657-L665)

### FlashProve execution system/commit/output head

I followed the code of the public revision from the entrance of `cp_prove` to the batch scheduler, GPU engine, opening of weights, output head, and file writing. Below are the processing and design trade-offs that can be seen from the code. The actual time for each item was not newly measured.

- **The final stage of encoding is directly connected to the Merkle leaf hash.** `SlabEncoder::leaves` encodes up to 16 lines at a time. It has an intermediate conversion buffer and a hash state for each column, and hashes the code obtained in the final stage on the spot. There is no need to maintain complete codewords for large tables. At opening, if the row format is correct, the sign of the lottery position is directly calculated by inner product with the generator matrix. If the formats do not match, re-encode and narrow down the final stage to the lottery position. Short mask codewords are created and used in their entirety at commit time. [Encoding and hashing](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/engine/encode_kernels.cuh#L466-L493) · [Code selection at opening](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/engine/engine_gpu.cuh#L961-L981)
- **Save the Merkle leaves and top layer and create the rest only when needed.**`lean` Path retains the leaf and at least 10 steps above the leaf. During opening, the subtree required for the authentication path is identified, and multiple queries that fall into the same subtree are recalculated at once. For a large tree with n leaves, the hash held will decrease from approximately 64n bytes to 32n bytes. A separate temporary area is required to recreate the selected subtree. Separate settings for returning the encoding work area and regenerating the necessary salt. [Regenerate subtree] (https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/engine/tree.cuh#L145-L191) · [Set data to retain] (https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/engine/engine_gpu.cuh#L74-L90)
- **Opening the weights inversely calculates the required code string from the original weights.** Collapse the weights into a row dimension on the first full weight scan. In the next scan, the coefficients of the short continuous interval to which the lottery position belongs are decomposed, and a result corresponding to the full-length transformation is obtained by the sum of products of the original quantization weights and the short transformation. In Maverick's configuration, the short interval is 128 positions, and the upper sum of products is shared by multiple lines. Re-scan the weights, but avoid storing and reading back huge codewords. [Two types of weight scanning] (https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/hash_commitment/hf_passes.cuh#L6-L42) · [Short interval encoding] (https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/hash_commitment/hf_open_side.cuh#L437-L452)
- **The weight transferred to the next batch is also used for opening the previous batch.** First, pass multiple requests through the same layer group while leaving the weights on the GPU. In `-overlap`, the weight opening of the previous batch enters the middle of each layer group of the next batch and reads the same weight that is now on the GPU. A mechanism by which previous and subsequent batches share the same transfer. This option is for composite weights only and is not included in the published real model weights speed. There is synchronization and borrowing of work space, and if the next batch cannot be prepared, it scans alone. [Layer order by group](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/prover/wave_order.cuh#L6-L72) · [Batch switching](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/prover/service.cuh#L145-L194)
- **Select the calculation method from the common factor layer of evaluation coefficients.**`plan_layers` bundles terms whose coefficients have the same coefficients in layers. After creating the lower partial product once, the common factor is applied, and on the GPU side, multiple stages are combined in a register. Even if the lottery positions are different, short code words may appear at the same position, and the coefficients of the generation matrix at that position are also reused. The multiplication number and work area are compared for each candidate depth, and this route is removed for inputs with small effects. [Intersection of coefficients](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/engine/fold.cuh#L1066-L1084) · [Select plan](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/engine/fold.cuh#L1453-L1502)
- **The output head does not keep logit and calculates the vocabulary in three parts.** Calculate logit for a piece of up to 8,192 vocabulary items. The first scan calculates the maximum value, the second scan creates a histogram of the differences for the selected token, and the third scan creates the difference that is left in the proof and the table reference value. Recalculating the same matrix product at the cost of maintaining a logit of the entire vocabulary x all positions. Differences in the entire vocabulary used for proof remain. [3 scans of output head] (https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/head/forward.cuh#L669-L717)
- **Add proof writing to cryptographic processing.** Separate the proof of each request into an individual first half, a part shared by the batch, and an individual second half. Write the first half in a temporary area in a separate thread during weight opening, and add it when the rest is completed. The calculations will be shared, but each proof file you distribute will include the shared parts. [Start exporting] (https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/prover/service.cuh#L219-L251) · [Addition of shared part and second half] (https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/prover/service.cuh#L475-L489)
- **Once the model settings have been decided, create a work table for the equations to be evaluated.** `g_setup_walk` makes the linear evaluation of the layer group a worktable only once in the same order as the verification side. Pass an evaluation point or value to the job that changes with each request. On the other hand, the general-purpose `CardArena` in the GPU engine clearly states in the header that it cannot be created with `cp_prove` and `cp_commit`. When discussing runtime memory design, we distinguish between the shared work area used by the actual ingress and the optional functionality of the engine. [Construction of work table] (https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/prover/layer_walk.cuh#L804-L813) · [Usage range of general arena] (https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/engine/arena.h#L6-L15)

### Interpreting FlashProve’s published performance

- In an apples-to-apples comparison of the published actual weights, it was 17.41 for 1 item at a time, 76.34 for 8 items, and 111.23 prefill tokens/sec for 24 items. If you increase the number of items from one to 24, the amount of processing will increase by approximately 6.4 times. Single average is 58.80 seconds. For 24 requests, the time allocated to each request was 9.21 seconds, and the batch time to complete the proof for each request was approximately 221 to 226 seconds. Up to 6 items share one weight scan, and 24 items share one weight opening. It cannot be separated from this comparison which effect accounts for how many seconds. [Performance data](https://github.com/anthropics/FlashProve/blob/main/guide/performance.md) · [Execution order](https://github.com/anthropics/FlashProve/blob/main/prover/prover/wave_order.cuh)
- Maverick has a total of 400B, but the valid parameters for one token are about 17B. FlashProve's MoE implementation aggregates tokens with selected experts and uses a quantized integer sum of products. On the other hand, commiting and opening weights involves scanning the entire weight table, so it does not only process 17B. The first half of Lookup, which uses small integers, and Sumcheck, which advances rounds within the GPU, are also factors that match the GPU's parallel processing in code. [Meta model specification](https://ai.meta.com/blog/llama-4-multimodal-intelligence) · [MoE implementation](https://github.com/anthropics/FlashProve/blob/main/prover/prover/forward_moe.cuh) · [Weight opening](https://github.com/anthropics/FlashProve/blob/main/prover/prover/fold_walk.cuh)
- The published value also includes calculations for all 1,024 positions when the inspection target is the following 1 token. In another clipped-gap experiment, with the same request and configuration, the value was 108.67 with reply inspection enabled and 108.73 prefill tokens/sec with it disabled. This is not a bench that has proofed all replies under the same strict greedy conditions, but the number of test locations alone does not explain publication speed either. The weight commit of about 39 minutes once and the validation of each response are not included in the online prover table. [Performance data](https://github.com/anthropics/FlashProve/blob/main/guide/performance.md)

## A design proposal to significantly speed up a single request in Qwen3

The comparison target is the same Qwen3-0.6B integer model, 28 layers in total, 1,024 tokens, and Top-8 in the last 4 positions. The measurement time for all 11 cores is 668.30 seconds, which is a total of 367.88 seconds from BitZ's first pack to prove output, 234.49 seconds for reverse order model proof and lookup, and 65.93 seconds for forward pass, Top-K, and others. Even if you set the BitZ side to 0 seconds, about 300 seconds remain. The following is a design in which three sections are removed from concurrent, and the generation time of a single request is compared. [All layer measurement] (#Measurement of all 28 layers after integrating repack and row dimension evaluation)

1. **Reduce data to prove from rounding.** In the current truncation, the sum of products A and the quotient Q determine remainder R = A − 2^k Q. Change this formula to a proof that connects all cells to a fixed range table, and omit the commit dedicated to the remainder. We maintain the meaning of rounding and 0 ≤ R < 2^k, and eliminate modulus crossing by linking it to the existing evaluation of sum of products and quotient. The remainder of Qwen3's gate, up, element product, and down alone is 14 bits, the width of the decimal part, and the current shape, and before packing the BitZ group, it is 637 MiB in all 28 layers (490 MiB for valid cells only). Use the difference between the new Lookup's multiplicity and aggregation, the existing witnesses it reads, and any newly required commits. Reductions in MLP alone are not enough to change the order of magnitude. Using the same idea, examine witness conditions that can be derived from existing expressions and range conditions that appear multiple times using Attention, Norm, and Activation. [Current rounding](src/layers/linear.rs#L111) · [FlashProve rounding](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L531-L546)
2. **Change the order of proofs so that the same evaluation can be reused.** Within the interval, lookups for rounding, clamping, and activation are grouped together with a table ID, and the evaluation point of the token axis is shared. At that point, the input is contracted once and proofed using Sumcheck, which bundles the sum of products of gate/up and Q/K/V with the same input. Attention assigns multiple tasks to heads and causal tiles of the same shape. Sumcheck chains between layers within the same section are maintained. When proceeding through an interval independently, commit the boundary residual once and connect both the previous and subsequent evaluations to it. For 4 layers divisions, there are 6 internal boundaries, 1,024 positions x width 1,024 x 32 bits, and the boundary data is 24 MiB as a raw table. Encoding, evaluation proof and additional intermediate commits are separate. The parallelism of an interval is determined by the execution time on a single GPU, including additional costs. [Sharing FlashProve evaluation points](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L149-L164) · [Connection between Atlas layers](src/models.rs#L508)
3. **Process from the small integer to the end of the proof on the GPU and compare the paths that do not preserve the codeword.** For forward pass, first Sumcheck round, integer witness generation uses integer sum of products while the value is small, and calculates by dividing it into a range that can be restored as an exact integer. Fields are used for calculations after folding with random numbers. On the GPU, the large folding is combined with the next partial sum, and the smaller round is proceeded within the device, including the transcript. The remaining witnesses commit in interval units, directly hash the encoding output, and open compares the PCS that can regenerate only the necessary code positions. The cost of repacking, recommitment, and column folding when continuing to use BitZ and the cost of encoding, evaluation reduction, and verification when replacing PCS are counted using the same data. Maintain the original integer output, upper bound, and soundness goals when changing field. [Sumcheck for small values](https://eprint.iacr.org/2024/1046) · [FlashProve folding on GPU](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/hiding/token_sumcheck.cuh#L148-L209) · [Encoding and opening](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/engine/engine_gpu.cuh#L915-L981)

| Current section | Actual measurements | Time budget to achieve 5 times the increase | Time budget to achieve the 10 times increase |
|---|---:|---:|---:|
| Commit/evaluation/proof output | 367.88 seconds | 55 seconds | 24 seconds |
| Model proof, Lookup | 234.49 seconds | 55 seconds | 30 seconds |
| forward pass, Top-K, Other | 65.93 seconds | 23 seconds | 12 seconds |
| Total | 668.30 seconds | 133 seconds | 66 seconds |

The budget is an example of allocation to meet each goal, not a predicted value after implementation. There is no estimate that it can be achieved with the same Mac. Verification time and memory, proof size, and generation RAM/VRAM are compared separately. The unit of comparison is one request proof including up to Top-8. The processing amount of multiple requests is another performance indicator.

### Proposal to prove Attention rounding and Softmax as one relationship

For Qwen3-0.6B's total 28 layers and 16 query head, the effective number of cells for causal attention is `28 × 16 × T × (T+1) / 2`. With a 14-bit fractional part and a head width of 128, the QK rounding remainder is currently recorded in 25 bits per cell to remove the factor of 2 by 3 bits from the score coefficient 1,448. This will give you the following amount. This is the value before padding, and the RSS, proof size, and net reduction after replacement are different. [Qwen3-0.6B model settings] (https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json) · [Score coefficient] (src/weights.rs#L497) · [QK remainder width] (src/layers/attention.rs#L228)

| Number of tokens | Number of valid cells | 25-bit remainder of QK |
|---:|---:|---:|
| 512 | 58,834,944 | 175 MiB |
| 1,024 | 235,110,400 | 701 MiB |
| 2,048 | 939,982,848 | 2.74 GiB |
| 8,192 | 15,034,220,544 | 43.76 GiB |

Let the unrounded QK sum of products of each cell be `A`, the scale as `B=2^25`, and the row shift as `s`. The difference that Softmax currently requires is `s-floor(A/B)`. This means that if you create an integer `D=B(s+1)-1-A`, it will match `floor(D/B)`. Therefore, the condition that the difference range is `[l,h]` can be directly proven using `Bl ≤ D ≤ B(h+1)-1`. The saturated range can be defined only by the lower limit. The configuration that separately commits the QK score, 25-bit remainder, and clamp excess amount is replaced with proof for this interval. If the interval proof requires another large witness, subtract that input and compare. Also maintains the integer `i32` condition and the elimination of wrapping on fields. [Current QK rounding](src/layers/linear.rs#L67) · [Current clamping and table lookup](src/layers/softmax.rs#L190)

An interval is created by grouping consecutive addresses that return the same `(output table value, row-sum table value, table value for the previous row shift)`. Recalculating the 14-bit fraction table from the Q62 integer expression in the code results in 118,617 intervals for 262,144 18-bit addresses. The last interval where all three are zero starts at addresses 261,202 and includes a difference greater than the original clamp. The section ID fits in 17 bits. The main effect is that addresses, rounding, and clamping can be handled under the same interval conditions, rather than shortening the ID by 1 bit. By leaving both the row sum and the previous row sum, you can maintain the current shift selection and fixed-point output. [Generate table](../crates/atlas-trace/src/semantics/softmax.rs#L40) · [Handling previous table value](src/protocol/lookup.rs#L44)

Currently, with the proof of `P × V`, all valid cells are scanned to contract the probability `P` to the row dimension, and the same probability is read again in the next Softmax Sumcheck. Using `V` that was evaluated earlier in the output channel direction, combine `P × V`, interval condition, and row sum into Sumcheck on the same causal tile. The contribution of each tile is returned with the weight of the original evaluation point, the final table value is connected to Lookup, and the unrounded QK is connected to Sumcheck of the inner product of Q and K. Maintain a public causal mask and share the same tile input on leaves. Compare the benefits of omitting the current scan, including the higher degree and per-tile evaluation request. [Contraction of current probability](src/layers/attention.rs#L563) · [Sumcheck of Softmax](src/layers/softmax.rs#L297)

 For forward pass, the fixed-point row shift is determined by a binary search that repeatedly reads all the row scores. By reusing tiles of integer sum of products and using the approximate log-sum-exp as the initial value, we can start searching in the current table from the neighborhood. The shifts to be adopted are limited to those in the same table that satisfy the current row sum and the previous row sum, and if the initial values are far apart, the range is expanded and the original binary search is returned. Candidate to reduce rescanning of rows while preserving current output. [Current shift search](src/layers/softmax.rs#L208)

There is no basis for considering this change alone to be a 10x initiative. With 1,024 tokens, even if the equivalent of 701 MiB could be erased with no additional cost, it would take about 31 seconds based on the assumption that BitZ's 367.88 seconds is simply proportional to 8,448 MiB. In a design aiming for 10x, in addition to compressing the witness, it is necessary to reduce the amount of work of the BitZ product tree and GKR (actually measured 172.55 seconds) for the remaining data. A comparison candidate is another PCS that uses one causal tile as the processing unit for the above proof, generates commit codes and hashes from the same data, and handles only the necessary code positions for evaluation proof. Compare the candidates using the original BitZ in terms of proof size, verification cost, and soundness. FlashProve's Attention, which divides the weighted sum by the denominator, is a fixed-point calculation and is calculated differently, so numerical specifications and speed are treated separately when comparing with that method. [BitZ actual measurement] (#Measurement of all 28 layers after integrating repacking and row dimension evaluation) · [FlashProve Attention] (https://github.com/anthropics/FlashProve/blob/main/docs/format/11-3-attention-segment.md)

### Implementation design and speed estimation

The comparison is Qwen3-0.6B with the same real model weights, total 28 layers, same token sequence, and one proof including Top-8 in the last 4 positions. Preserve arithmetic results and rounding rules. The standard for Mac is 668.30 seconds with 11 threads. The GPU proposal is a trial calculation using different hardware assuming one H100.

#### Attention used with existing BitZ

1. forward pass calculates the same current score from the unrounded QK sum of products `A` and calculates the row shift and output on the fly using the existing table. The per-cell data to be persisted is the existing table address `a`, non-negative excess of clamp `e`, rounding remainder `r`. Uncommit independent scores. Proof `A = B(s-a-e)+r`, `0 ≤ r < B`, and `e(a-M)=0` with the same range constraints as the current one, with the denominator after rearranging the factors of 2 as `B`, the row shift as `s`, and the maximum address of the table as `M`. Table addresses are bound to the domain of the table. The current rounding and clamping is restored from this expression. The `i32` constraint on the score removes the commit only if it can be derived from the component upper bound of the certified Q/K, and otherwise includes another range proof in the cost. Computes a safe upper bound for an integer expression and eliminates solutions that straddle the modulus of field.
2. Reverse order uses the V evaluated on the output channel axis at each key position. Sumcheck on the tile summarizes the assertion of `P × V` and the conditions of rounding, clamping, and two row sums using random coefficients. Process tiles of uniform size in parallel, add the partial sums of the same round, and then generate a common challenge. Calculate the coefficients of the causal boundary mask and the prefix coordinates of the evaluation point from the public shape. We constrain the lookup probabilities and values for the row sum at the end of the tile, and connect the unrounded QK to the dot product proof of Q/K. Sumcheck's random number is drawn after binding the witness and the initial claim. We do not use a configuration in which tiles are proofed independently and then connected using arbitrary coefficients. The Sumcheck chain between layers remains as is. [Current probability scanning](src/layers/attention.rs#L563) · [Current QK termination](src/layers/attention.rs#L414)
3. A candidate for reducing to remainder is to select the public interval in the previous section using Lookup and constrain the distance `D-B*l` found from the unrounded sum of products to `[0,B*(h-l+1))`. Divide the distance into a lower part of 25 bits and an upper part determined by the interval width. If the interval width is 1, confirmation of the lower 25 bits is still required. If you commit a new distance bit string of the same width to an existing BitZ, the reduction in remainder itself is zero. Replace here only if the total witness amount and calculation of the new range Lookup are advantageous.

#### GPU and PCS

On the GPU, integer forward pass, table lookup, Sumcheck folding, and encoding proceed from the same tile buffer. For large rounds, folding and the next partial sum are performed using the same kernel, and for rounds with fewer elements in field, the process is combined up to the generation of a challenge. If there are 8 columns of 128 x 128 cells and 16 bytes, the working area for one tile is 2 MiB. 64 MiB when processing 16 tiles with double buffer. This does not include Q/K/V, model weights, Lookups, PCS workspaces, or overall peaks.

PCS organizes the range proof and the witnesses required for Lookup into a table with a common token evaluation point. Fixed table values and shapes are also reconfigured on the verification side. The FlashProve type row Reed–Solomon and column Merkle methods are candidates for comparison. Calculate the hash of the entire code string at commit time and save the entire code string. In evaluation proof, linear evaluation constrained to the same codeword as the original table is proven using an existing protocol with low degree property and random column queries. Regenerate the drawn columns from the original table. Within a group, items that can share evaluation points are grouped together, and the cost of reduction to align points from different groups is also counted. When reusing FlashProve fields and proof parameters, calculate the soundness budget and integer upper bound using that configuration. [FlashProve encoding and evaluation proof](https://github.com/anthropics/FlashProve/blob/main/docs/protocol.md#5-tools) · [Encoding processing on GPU](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/engine/engine_gpu.cuh#L915-L981)

#### Conditional runtime estimates

| 1,024 tokens and Top-8 included | Export evaluation proof from commit | Model proof and Lookup | forward pass, Top-K, and others | Total |
|---|---:|---:|---:|---:|
| Current Mac/11 threads | 367.88 seconds | 234.49 seconds | 65.93 seconds | 668.30 seconds |
| Summarizing Attention - Same Mac and BitZ | 348-353 seconds | 191-218 seconds | 58-66 seconds | Approximately 600-640 seconds |
| Attention and PCS redesign/one H100 | 60-125 seconds | 45-95 seconds | 18-35 seconds | Approx. 125-255 seconds |

The Mac example assumes the current variable-width QK score averages 12-16 bits, and if it can be removed without additional range witness . The reduction is 336-448 MiB before padding, and an approximation where the time on the BitZ side is proportional to the amount of data is 15-20 seconds. Assuming Attention is 30-45% of model proof and Lookup, and that part is 1.3-1.7 times faster, 16-43 seconds. Forward pass is assumed to have a maximum effect of reducing rereading of strict shift search by 8 seconds. Each assumption is distinguished from the actual value. This prediction deviates if additional scope witnesses or higher-order Sumchecks increase the time.

The H100 proposal is an engineering calculation assuming that each section of the actual measurement is roughly 3 to 6 times larger on the BitZ side, 2.5 to 5 times more on the model proof, and 1.9 to 3.7 times larger on the forward pass. It includes not only GPU but also witness reduction and PCS changes. No benefit is expected from overlapping execution of sections. If it were multiplied by 10, the upper bound would be 66.83 seconds for the same whole. Even on the bullish side above, there is a difference of about 2 times, and it needs to be compressed to 24 seconds for PCS, 30 seconds for model proof and lookup, and about 13 seconds for rest. Above 2,048 tokens, while the table capacity grows with the number of causal cells, the MLP and other parts grow in a different way, so we do not extrapolate from the speed multiplier of 1,024 tokens. Place generated RAM/VRAM, size of proof file and temporary file, and verification time on independent comparison axes. These figures do not include the overall forecast.

#### When using Metal on the same Mac

Targets are 28 layers in total, 1,024 tokens, and 1 item from Top-8. Candidates for putting on Metal are a large product tree of BitZ in independent groups, folding, repacking and projection, and a forward pass of exact integer sum of products . Compare with the current proof format. Metal's shared buffer allows the CPU and GPU to reference the same data. Pass large operations of groups or tiles together and synchronize with the required results for the next round. Since the same memory bandwidth is used, no benefit is expected from redundant execution of CPU and GPU. Small terminations and transcripts start on the CPU. Measures physical memory including GPU buffers and peaks when data is expanded. [Metal shared memory](https://developer.apple.com/documentation/metal/mtlresourceoptions/storagemodeshared)

Assuming that the actual product tree, GKR 172.55 seconds, repack and projection 76.52 seconds are both multiplied by 4, forward pass 55.14 seconds is doubled, and other sections are the same, the total time is approximately 454 seconds. It is not a predicted value that assumes that this multiplier will be obtained by porting, but a trial calculation that looks at the remaining time even if each section is sped up. The 234.49 seconds of model proof and Lookup alone are 3 minutes and 54 seconds, so in order to shorten the entire time to 2 to 4 minutes, it is necessary to remove Causal Attention and table proof in this section as well. To determine whether each field calculation will be faster on the GPU or whether it will compete for bandwidth in actual processing, evaluate one group from commit to evaluation proof.

Metal is also used for proof of reverse order in the model. Current Sumcheck collapses the sequence on the CPU and then reads the sequence again to find the next round of partial sums. In large rounds of Softmax and MLP, these two are combined into the same tile process. The columns are kept on the GPU side, and only the round coefficients are returned in the transcript that is left on the CPU side. Maintains the order of challenges, operations for each term, and proof connections between layers. The smaller round is compared to the CPU. In addition to the above estimate of 454 seconds, if the entire reverse order model proof 171.65 seconds is doubled, it will be approximately 368 seconds. If Lookup 62.83 seconds in a separate measurement section were doubled, it would be approximately 337 seconds. Assuming that the entire interval is doubled, it cannot be calculated from doubling the individual kernels. [CPU side folding](src/protocol/sumcheck.rs#L474) · [Next round partial sum](src/protocol/sumcheck.rs#L518)

#### Different Metal designs for model Sumcheck and BitZ

- **Model FP119 handles four 32-bit integers.** Since the modulus is `2^119 - 69`, we can multiply the multiplication result above 119 bits by 69 and add it below twice, and then normalize it at the end. Integer inputs and public row/column coefficients are kept at their original width until read into the tile. In large rounds, the folded value from the current challenge is left in the register, and the partial sum of the coefficients for the next round is calculated. Write back only the values needed in the next round. The formula for calculating the sum of products can fit into 247 bits if it is a product of 512 terms of normalized 119-bit elements, so it is a candidate for calculating the remainder by combining them with partial sums. For high degree expressions, find the upper bound separately. Targets are Softmax, MLP, and Sumcheck with large matrix products. The point at which small processing at the end is returned to the CPU is selected based on actual proof, including synchronization time. [Model body](src/protocol/field.rs#L13) · [Current folding and partial sums](src/protocol/sumcheck.rs#L518)
- **BitZ's GKR is a binary extension field and Mac CPU is strong.** Calculation is different from model side FP119. BitZ's dependent code includes carry-less multiplication `PMULL` for Apple Silicon. Compare the speed on Metal with this route. Since BitZ evaluates the initial round input from a packed table and a small LUT, the GPU also reads the packed data and writes only the upper nodes of the product tree and the partial sum of the round. BitZ uses the CPU and whichever is faster for the entire time of each group. [Body of GKR](vendor/world-bitz/gkr/src/lib.rs#L8) · [Evaluation of packed input](vendor/world-bitz/gkr/src/bounded.rs#L8)
- **Lookup changes the way you write to a table.** Currently adds field elements to the address bin on each read. On the GPU, it is divided into buckets based on high-order addresses, and the additions for each low-order address are summarized. If processing is overlapped with another GPU processing while maintaining the chain, the CPU and GPU use the same memory bandwidth, so the profit from overlap is not added to the calculation. [Lookup aggregation](src/protocol/lookup.rs#L178) · [Metal bandwidth measurement](https://developer.apple.com/documentation/xcode/measuring-the-gpus-use-of-memory-bandwidth)

Qwen3-0.6B, 1,024 tokens, total 28 layers, including the last 4 positions of Top-8. Common assumptions are repacking, projection 4x, and forward pass 2x. Furthermore, if 65% of model proof 171.65 seconds and 50% of Lookup 62.83 seconds can be tripled, it will take about 488 seconds if BitZ's GKR is left on the CPU, and about 359 seconds if GKR is also quadrupled. The ratio and each magnification that can be transferred to the GPU are not actual measured values. There is a difference of about 129 seconds depending on whether GKR remains a CPU or not, so choose different arithmetic and data arrangement on the model side and BitZ side. In addition to the execution time of individual processes, we compare CPU and GPU latency, overall physical memory, and verification results.

#### The shape of computation that FlashProve is changing for GPUs

FlashProve's Range Lookup reads the 16-bit keys directly near the leaves, instead of expanding the entire product tree as an array of extension fields and rereading it each round. Expand the product `(α-k)(α-k')` of two leaves and tally the product of small values, the linear term of each key, and the constant term separately. The lower part of the equal weight is converted once to a signed byte, shared among multiple trees, and passed to the small integer sum of products. We put together the 8×8 cross terms used in the first three rounds, and then fold the smaller results in order based on the challenges we receive. The first thing to calculate is the term that does not depend on the challenge. Keep transcripts in order. The second half, token Sumcheck, leaves a small array and transcript in the GPU, and conversely reduces startup and synchronization between rounds. [Initial 3 rounds of Lookup leaves](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/hiding/forest_fused_first.cuh#L4-L38) · [Second half of token Sumcheck](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/hiding/token_rounds.cuh#L117-L152)

If we adopt it in Atlas, we will compare the idea of concurrently aggregating the terms necessary for the first 2 to 3 rounds from the compressed input using the same integer model's sum of products or degree 2 evaluation reduction with fusion in each round. As an example, if we bundle three variables together before the product of two inputs, we get an 8x8 cross term. Since formulas that increase the product factor have more combinations, we do not apply them to the entire high-degree formula of Softmax or MLP, but look for independent low-degree parts. Since BitZ's GKR is a binary extension field, it is not treated as a diversion of FlashProve's integer sum of products itself. Compare the effects of short challenge waits and reducing read and write of small witnesses, including increased sum of products and register usage.

In addition to localizing work within a single request, FlashProve aims to increase throughput by sharing weight scans and evaluation proofs across multiple requests. Proceed with independent proofs for each request and merge into a common weight evaluation. The actual model weights of Llama 4 Maverick was measured using one H100, 24 CPU cores, and 232 GB of weight transferred from the host. It takes approximately 58.8 seconds for a single item, and approximately 221 to 226 seconds for 24 items. For Atlas, which wants to shorten a single Top-8 proof, first apply the idea of processing narrow integers and performing multiple calculations while the same data is nearby. The contribution of each kernel and the multiplier of Metal are not estimated from published values. [Author's technical report §5.4–6](https://assets.claude.com/8e1d181a83015078581c92d896757041713f0160.pdf#page=15) · [Measurement conditions](https://github.com/anthropics/FlashProve/blob/main/guide/performance.md)

#### When applying LogUpGKR and FlashProve Lookup to Atlas

FlashProve's technical report cites grand product and LogUpGKR as common Lookup methods. The public implementation of Lookup is a grand product that compares the product of input linear factors and the product of the front factor raised to the power of the number of occurrences. Papini/Haböck's LogUpGKR summarizes the sum side using a fraction tree, and commits mainly the number of occurrences in the table in addition to the existing input polynomial. Both methods require a connection between the key on the leaf and the assertion on the model side. [FlashProve implementation and source correspondence](https://github.com/anthropics/FlashProve/blob/main/PUBLISHED-WORKS.md) · [LogUpGKR](https://eprint.iacr.org/2023/1284)

- **First, a candidate with a small design is Range Lookup, which can derive the key from existing operations.** The rounding remainder is the value obtained by subtracting the scaled output from the unrounded inner product, so by connecting the evaluation claim for the two values to the evaluation point of the leaf of the fraction tree, we can remove the independent bit planes of the remainder. If you want to check the 25-bit remainder using a small table, you will also need an expression that binds the upper and lower parts and restores the original remainder. Add the digit witness and the cost of the tree and compare it with the current situation of using BitZ's bit plane. Since no additional function output is required, the cost of key binding can be isolated.
- **A big candidate is Attention's Softmax Lookup.** The current 18-bit address is divided into 6 blocks of 3 bits each, reserving 8 one-hot bits in each block. If the same address can be bound to BitZ as an 18-bit integer, the address cost alone will be reduced from 48 to 18 bits. Qwen3-0.6B, the difference in capacity based on the effective cell of 1,024 tokens in all 28 layers is approximately 841 MiB. A simple conversion of 367.88 seconds related to BitZ is approximately 37 seconds, assuming that it is proportional to 8,448 MiB after padding. This is not an actual measurement of the remaining bits or the net difference after replacement. To guarantee the same table lookup in LogUpGKR, the existing Softmax proof constrains the same set, which includes not only the addresses passed, but also the table values of probability and row sum. Also include in the comparison when new commits for table values or reductions of evaluation points are required. [Atlas Lookup address](src/protocol/lookup.rs#L64) · [Softmax table value](src/layers/softmax.rs#L456)

In terms of design, the model is FP119, and the table ID, input, and output are grouped into one key using random numbers. Constrain the reference column and number of occurrences before the challenge, and connect the same values in the leaves of the fraction tree to the Sumcheck chain or PCS. Interpretation of occurrences, upper bound, padding, denominator zeros, and overall soundness budget. If the number of occurrences is directly transferred to the binary field of BitZ, only odd and even numbers can be expressed. The existing BitZ carries the evaluation proof, and when using LogUpGKR, the time and memory for both the tree and BitZ are accounted for.

Metal's design compares LogUpGKR and FlashProve type grand products as other candidates. The 8×8 calculation that shares the first three rounds of FlashProve is a trick that uses the small integer leaves of the product tree. The idea of starting from a narrow integer can be used for LogUpGKR, but since it is a calculation that combines numerator and denominator trees, it does not assume the same CUDA kernel or speed. The selection is made using the cost of connecting Lookup and evaluation on the model side, the reduction in BitZ, and the work area of the tree.

#### Past actual measurements carried over to this review

- Comparing the old 1,024 tokens and 4 threads, the existing one-hot split configuration took 71.85 seconds to generate and 2.07 seconds to look up. The two configurations in which some bit strings are used reduce the input capacity after padding to 400/416 MiB, while generating 76.73/75.98 seconds and Lookup 8.35/7.25 seconds. The LogUpGKR comparison not only estimates the speed from the bit width of the address, but also includes processing that connects the key with the existing evaluation. [Comparison of groups and work areas] (#Effects of dividing groups and effects of work areas within groups)
- In the stage measurement of the old 2,048 tokens, first 2 layers, and 4 threads, Sumcheck of the Lookup public table takes 0.62 seconds, partial sum for division takes 0.26 seconds, and Sumcheck connecting addresses takes 17.40 seconds. When Metalizing Lookup, measurement targets include not only the small front side of the end, but also the process of scanning addresses and establishing assertions. [Breakdown of 2,048 tokens](#2048 tokens first 2 layers)
- Comparing the old capacity with 512 rows (464 MiB after padding), it takes 68.92 seconds when centered on 128 MiB and 59.24 seconds when centered on 32 MiB. Expanding the work area centered on 64 MiB takes 59.19 seconds, with a peak of 4.14 GiB to 4.31 GiB. In Metal, the difference from the CPU is calculated for the same group shape, and the difference when the shape is changed is counted separately.
- The overall standard is Qwen3-0.6B, total 28 layers, 1,024 tokens, Top-8 included, 11 threads in 668.30 seconds, peak physical memory 5.71 GiB. Compare the old trial with the same input, number of layers, number of threads, and settings to see the difference. Do not directly add or subtract the time from the old trial to the overall trial calculation. Actual measurements using the new routes for LogUpGKR and Metal are not available here. [Reference measurement of all layers] (#Measurement of all 28 layers after integrating repack and row dimension evaluation)

### Experimenting with FP119 Sumcheck on M3 Pro

Apple M3 Pro, CPU 11 threads, 18 GiB, macOS 15.7.4. The Softmax 13-column/degree 4 formula was applied directly to the composite FP119 input. The CPU uses World BitZ's `Fq<2^119-69>` and Rayon, and is a comparator that calculates column folding and partial sums in the same order as Atlas. Metal represents FP119 as 32 bits x 4 and transfers it using a shared buffer. The results of one round are 4 evaluation values and all collapsed columns are compared with the CPU. The input contains 0 and the value immediately before the modulus. Timing is the median of 5 times after warm-up. GPU time includes command creation and waiting, and CPU aggregation of partial sums. Input generation, library compilation, and initial buffer allocation were placed outside.

| Number of starting cells (each column) | CPU 11 threads | Fastest Metal 2 kernel | Fastest Metal 1 kernel |
|---:|---:|---:|---:|
| 256 | 0.0369 ms | 0.2122 ms | 0.2849 ms |
| 16,384 | 1.0868 ms | 0.2878 ms | 0.3166 ms |
| 131,072 | 3.8805 ms | 1.0065 ms | 0.8958 ms |
| 1,048,576 | 25.1753 ms | 5.1453 ms | 4.5019 ms |

With 1,048,576 cells, one kernel is 5.59 times faster than the CPU, and about 12.5% faster than the GPU's two-kernel method. With 16,384 cells, 2 kernels are faster even on GPU, and with 256 cells, CPU has an advantage. This is not a measurement value obtained by executing the entire current code on the CPU. It does not include the initial round compression input expansion, table lookup, causal mask generation, or the actual Atlas proof output.

We also conducted an experiment in which we alternately used shared buffers on the GPU and returned them to the CPU in the middle. The four values of each round are returned to the CPU, the next random number is generated using SHA-256 for bench use, and the next round is started. Not intended to be a transcript of the real protocol or a substitute for PoW, but a load to include inter-round dependencies and GPU latency. The output of all rounds matched the CPU.

| Starting cell count (each column) | CPU only | Metal to the end | CPU if less than 1,024 cells | CPU if less than 4,096 cells | CPU if less than 16,384 cells |
|---:|---:|---:|---:|---:|---:|
| 131,072 | 10.7464 ms | 6.2953 ms | 3.3878 ms | 3.7578 ms | 4.6758 ms |
| 1,048,576 | 58.9355 ms | 14.3677 ms | 11.5870 ms | 12.0857 ms | 13.2675 ms |

The fastest speed this time is the configuration that passes less than 1,024 cells to the CPU, which is 3.17 times and 5.09 times, respectively. The number of starting cells is the same length for all columns. The selection boundary depends on these 13 columns, degree 4, and the measuring machine. When determining the Atlas main implementation, include the cost of reading the actual Softmax compact input directly to avoid losing bandwidth during initial redeployment. Lookup association, LogUpGKR, BitZ binary GKR, generation time and peak memory of all models are not subject to this experiment.

### Metal Sumcheck on actual Qwen3-0.6B data

Using the same Qwen3-0.6B real model weights, 14-bit fractional part, and the same 1,024 tokens and the first 512 tokens as the standard for all layers, we obtained the score of the first query head of the first layer, the bit-packed 18-bit table address, the excess amount of clamps, the row statistics, and the integer table from Atlas's forward pass. M3 Pro, CPU 11 threads. On the bench, we used the evaluation point we had created definitively and the actual Softmax 13-column/degree 4 formula to generate the next challenge in SHA-256 from the round results. Other processes such as Atlas transcripts, PoW, and proof generation are excluded. Except for reading input files, preparing tables and allocating buffers, includes copying traces to shared buffers, GPU synchronization and switching to CPU. Median of 5 times after warm-up.

CPU and Metal direct input eliminates the process of writing out the first 13 columns loaded with FP119. In the first round and the next folding, read the scores, addresses, and tables of the tiles on the fly. From then on, the collapsed column will be reused. The Metal expansion method for comparison writes out all 13 columns expanded to the initial aggregation and concurrent. As before, the remaining less than 1,024 cells are passed to the CPU. The output 4 values of each round matched the CPU for both Metal paths.

| Token | CPU 11 threads | Metal Expand 13 columns first | Read Metal compressed input directly | Capacity of folding buffer (deploy → direct) |
|---:|---:|---:|---:|---:|
| 512 | 22.58 ms | 6.56 ms | 5.83 ms | 91 → 39 MiB |
| 1,024 | 74.80 ms | 15.68 ms | 15.17 ms | 364 → 156 MiB |

512 tokens had 1 group with 128 threads, and 1,024 tokens had 64 threads, which matched the conditions for both GPU routes. The median values comparing 64, 128, and 256 direct inputs were 6.17/5.83/5.83 ms for 512 tokens and 15.17/15.32/17.11 ms for 1,024 tokens, respectively. Direct input with 1,024 tokens is approximately 4.9 times faster than the CPU. The time for the initial two rounds in the GPU is 8.25 ms for direct input and 8.76 ms for first expansion. The difference in work area is greater than the overall difference. The buffer capacity is separate from the peak memory of all processes.

- Out of 524,800 valid cells, 1,923 cells (approximately 0.37%) have a non-zero clamp excess amount of 1,024 tokens. However, there is at least one in all 31 tiles. The current restored format has the entire corresponding tile as `i64`. The same bench input was reduced from 9.59 MiB to 5.48 MiB when I tried reading only non-zero values with a bitmap of every 32 cells and a cumulative count. Direct input of 1,024 tokens typically takes 14.77 to 15.37 ms for interleaved comparisons, and 15.81 to 16.57 ms for sparse format. The sparse format is a candidate for reducing memory, and there was no speed improvement. This is a comparison of the sample for transfer and the format after restoration, and is separate from the variable-width encoding that Atlas uses when saving. [Current save and extract](src/protocol/storage.rs#L136)
- The next major reduction candidate is to keep the 3 row statistics columns, the mask in the first column, the 2 columns of evaluation coefficients created by cross product, and the row evaluation coefficients for each axis among the 13 columns after the first time. Of the current 156 MiB alternating buffer with 1,024 tokens, if you increase the number of columns held per cell to 6 columns, this would be equivalent to 72 MiB. The time including the calculation to create the coefficients, the causal mask, and the actual protocol has not been measured. [Current Softmax column configuration](src/layers/softmax.rs#L347)

### Metal integrated into Atlas

The `metal` feature was connected to Softmax and MLP activation, and Lookup address matching that summarizes multiple reads. Proof generation uses the same Sumcheck transcript as before and is verified with the same CPU verifier. Softmax stores only 6 out of 13 columns in the folding buffer, and the rest are stored as row and column coefficients. Larger rounds fuse folding and the next partial sum, and rounds less than 1,024 cells are passed to the CPU. BitZ's top product tree and dense GKR rounds are switched for comparison. BitZ's dedicated processing of packed leaves is performed by the CPU. [Switching round trip](src/protocol/sumcheck.rs) · [Metal shader](src/protocol/metal/round.metal)

M3 Pro, 11 threads, Qwen3-0.6B real model weights top 1 layer, same 1,024 tokens as in the past, last 4 positions Top-8, 512 rows, FP119. After generating it in a file, I verified it on the CPU. Generate and validate once per row. Generation time excludes weights and model loading. Peak physical memory is process-wide.

| Configuration | proof generation | model reverse order | Lookup | peak physical memory |
|---|---:|---:|---:|---:|
| CPU | 25.88 seconds | 6.20 seconds | 2.28 seconds | 2.89 GiB |
| Model and Lookup to Metal | 23.83 seconds | 5.24 seconds | 1.31 seconds | 3.00 GiB |
| Above plus BitZ top product tree Metal | 25.17 seconds | 5.37 seconds | 1.30 seconds | 3.04 GiB |
| Model and Lookup, BitZ dense GKR round in Metal | 28.70 seconds | 5.27 seconds | 1.30 seconds | 2.97 GiB |
| Model and Lookup, BitZ top product tree and dense GKR round Metal | 29.95 seconds | 5.29 seconds | 1.29 seconds | 3.02 GiB |

All verifications were successful, and the Top-8 ID, logit, and 83,701,649-byte proof digest matched. The configuration where the model and Lookup were run on Metal was 2.05 seconds faster than on CPU, with a peak gain of about 0.10 GiB. The GPU version of BitZ becomes slow under these conditions, so the default is CPU. The GKR results are based on some dense rounds transferred to Metal, and do not represent the effect of all GKR GPU porting. No extrapolation is made to the numbers for all 28 layers.

#### Cost of creating trees using Lookup alternatives

Starting from the same first head as in the previous section, we used a Softmax table with 524,800 valid keys and 262,144 rows. Addresses and two types of table values were combined using the same FP119 coefficient, and the identity established between the input and the number of occurrences in the table was verified using 11 CPU threads. The FlashProve type comparison is a key product tree and a power product of the front side. The LogUpGKR type comparison involves building a tree that holds the numerator and denominator on both the key side and the front side. Table aggregation, challenge generation, tree GKR proofs, reductions to existing claims, and BitZ evaluation proofs are all out of time.

| Configuration | Key side | Front side |
|---|---:|---:|
| Multiplication tree | 2.77 ms | 0.92 ms |
| LogUpGKR Fraction Tree | 5.57 ms | 2.15 ms |

The route that speeds up the current Lookup using Metal is included in the main implementation. Comparing the above two methods to replace Lookup in the main implementation needs to include the commit that binds the key and the table value actually used, and the process that connects the end of the tree to the evaluation of the model. From the table above, the overall speed of the methods cannot be compared.

### The reason why the effect of Metal was small overall and the reduction of BitZ's waiting time

Additional time was added including the top 1 layer of Qwen3-0.6B, 1,024 tokens, and Top-8. Total Softmax Sumcheck for 16 heads is CPU 1.490 seconds, Metal 0.645 seconds. The main implementation is 2.31 times faster than the 4.9 times seen in the individual head experiment. Metal's main implementation includes the actual transcript, PoW, input preparation, and GPU synchronization. The total preparation time for the 20 GPU operations used (Softmax 16, MLP 1, Lookup 3) was 0.311 seconds. The CPU processing time to evaluate tiles at the end of Softmax remains approximately 0.47 seconds. Even if the lookup table verification and reverse order proofs are all free, 17.26 seconds out of 25.82 seconds for 1 layer remains. In past measurements of all layers, BitZ preparation, evaluation proof, and output took approximately 368 seconds (55% of the total).

In BitZ, while maintaining the order in which all groups' commitments are added to the transcript and the order in which evaluations are reduced, the next group's repacking and evaluation preparation are overlapped with the previous group's independent BitZ evaluation proof. The buffer consists of one group in preparation and one group in proof. Proofs are output in the order of publication. When called from a Rayon worker, if there is one thread, if there is one group, or if the worker thread cannot be started, proceed in series. In addition, the product of an integer value and FP119 separates the sign and magnitude, and uses the modulus form to multiply integers of 64 bits or less by a dedicated operation. projection, the end of the tile, and the aggregation of integers on the BitZ side. At the end of the tile, make the sum of the column dimensions and then multiply by the weight of each row.

M3 Pro, 11 threads, Qwen3-0.6B top 2 layers, 1,024 tokens, last 4 positions Top-8, 512 rows, FP119. In all lines, the model and Lookup are Metal, and the BitZ main implementation is CPU. Each configuration was measured once with the same input. In the original serial path, BitZ's evaluation preparation took 6.79 seconds, and BitZ's evaluation proof and output took 14.41 seconds. The cumulative time of each interval after duplication includes concurrent execution, so it is not added to the total time.

| Configuration | proof generation | Reverse order of model | Lookup | Peak physical memory |
|---|---:|---:|---:|---:|
| Previous implementation, processing BitZ groups serially | 45.78 seconds | 10.25 seconds | 4.00 seconds | 2.94 GiB |
| Preparation of BitZ group and evaluation proof | 40.13 seconds | 10.22 seconds | 3.95 seconds | 2.97 GiB |
| Change the above + integer projection and tile end | 37.83 seconds | 9.18 seconds | 3.94 seconds | 2.95 GiB |

Each proof was verified using the CPU, and the Top-8 ID, logit, proof size 162,846,509 bytes, and proof digest matched. 2 layers is 7.95 seconds (17.4%) shorter than the previous time. Actual measurements after changes in all 28 layers are not included in this table. [BitZ group processing](src/protocol/opening.rs) · [Product of integer and FP119](src/protocol/field.rs)

### BitZ input and GKR re-aggregation

Real weight of Qwen3-0.6B, total 28 layers, 1,024 tokens of past input A, Top-8 in the last 4 positions. With a temporary build of the latest code, I executed forward pass and recorded each range/Lookup, and tallied each BitZ slot by creation location and purpose. Capacity including rounding for each slot. The total before packing into the outer group is 8,440.89 MiB, and after grouping it is 264 pieces / 8,448 MiB. The proof generation time was not remeasured. Lookups in the table can be distinguished by Softmax causal tiles and SiLU shapes.

| Data passed to BitZ | Capacity |
|---|---:|
| QK rounding remainder | 743.75 MiB |
| Rounded QK score | 570.49 MiB |
| Others | 3,007.03 MiB |
| Norm's row statistics | 15.42 MiB |
| Norm quotient, output, affine remainder | 1,001.50 MiB |
| Norm division remainder | 319.17 MiB |
| Difference to the divisor of Norm | 319.11 MiB |
| Softmax clamp excess amount | 364.42 MiB |
| Softmax one-hot address | 1,428.00 MiB |
| SiLU one-hot address | 672.00 MiB |

- 3,106.66 MiB for Softmax address, rounded QK score, QK remainder, and clamp excess amount. 1,655.20 MiB for the whole Norm. These two locations account for 56.4% of the slot capacity. Assuming previous QK scores averaged 12-16 bits. The value weighted by the actual tile capacity is approximately 19.18 bits, and the rounded score alone is 570.49 MiB. Does not include the cost of alternative methods that preserve range constraints.
- The difference between Norm's remainder and the divisor is 638.28 MiB. The difference `gap = dev - 1 - rem` is determined by the same divisor and remainder. Even if a design is adopted that does not commit as a separate bit string, the cost of proving `0 ≤ rem < dev` is required. Changing the representation of this data is a bigger candidate for reduction than the approximately 7 MiB of free grouping. [Norm commit](src/layers/norm.rs#L210) · [Expression that constrains two ranges](src/layers/norm.rs#L280)
- Re-aggregating the past 668.30 seconds of raw logs shows that 264 groups of `Prove GKR` are 156.94 seconds, and the parent interval including the creation of the product tree is 172.55 seconds. The dense GPU path starts after proving the lower layer rounds from the compression bits. The bottom layer of the 32 MiB group has the same 268,435,456 child nodes as the original bit, and 4 rounds are the compression path until reaching the upper bound of 16,777,216 dense children. Spreading it all out into 16-byte body elements is equivalent to 4 GiB. When comparing GPUs, the focus is on the compression path rather than the subsequent dense calculations. [Compressed rounds and dense path bounds](vendor/world-bitz/gkr/src/bounded.rs#L187)
- In the second round of the bottom layer, there is already a CPU implementation that XORs the equivalent weights for each bit pattern and then calculates the product of the fields together. In the first round, the four inputs for each cell are bits, and if the row images are the same, there are 16 possible combinations. Similarly, the weights of sum of products can be summarized first. From the third round onwards, the number of combinations of bound coordinates increases, so rather than creating a table of all patterns, we will compare the method of decomposing the expression and reducing it to the product of a small number of bit sets. The time of the compression path alone and the rate of this change have not been measured. [Existing 2nd round](vendor/world-bitz/gkr/src/bounded.rs#L385)
- For 512 rows, 32 MiB groups, and 264 pieces, the folding value that BitZ sends in each column alone is `264 × 524,288 × 16 = 2,214,592,512` bytes (2.0625 GiB). Approximately 95.4% of the measured proof 2,321,138,518 bytes. To significantly reduce the proof size, we need to modify this message. In terms of speed, folding the same log column took 8.23 seconds and exporting it took 4.13 seconds. The effect on proof size and the effect on reducing GKR calculation are different. [Send BitZ column by column](vendor/world-bitz/prover/src/fold.rs#L69)

#### Design conditions when aiming for several minutes

The comparison is the same M3 Pro, Qwen3-0.6B total 28 layers, 1,024 tokens, Top-8 in the last 4 positions. Even if you remove all BitZ related 367.88 seconds from the old all layer measurement of 668.30 seconds, it is 300.42 seconds. An example of a 2 minute time budget is 35 seconds for commit and evaluation proof, 55 seconds for model proof and lookup, 30 seconds for forward pass/Top-8 and everything else. It is an allocation that meets a target, not a predicted value.

BitZ alternative candidates are configured to proceed directly to evaluation on the same FP119 from small integer values. Attention and Norm are 56.4% of the current slot capacity, so we use both actual witnesses and evaluation requests to compare encoding, commit, range/Lookup, connection to the end of Sumcheck, and evaluation proof all at once. When packing integers into field elements, we constrain that the range of each integer and the evaluation value used by proof come from the same packed value. The modulus of FP119 is `2^119 - 69` and the binary value of `p-1` is 1. This method cannot be directly applied to the method of using a multiplicative FFT with a large power of 2 size using this field. Include PCS in the candidates, such as BrakingBase, where it is difficult to select the field. The time required for M3 is not estimated based on the complexity in the paper. [FP119 definition](src/protocol/field.rs#L13) · [BrakingBase](https://eprint.iacr.org/2024/1825)

On the model side, we combine the product of Softmax's row sum and the value vector and Sumcheck of matrix projection that uses the same input, and share public weights and small integers on tiles. The target to reduce is the number of scans and terminal evaluation. Maintain the Sumcheck chain between layers, current integer model, verification target, and soundness standards.

#### QK integer upper bound with public parameters

The gain of RMSNorm for Q/K of each layer was extracted from the real model weights of Qwen3-0.6B, and the absolute value upper bound of the QK score that does not depend on the input token sequence was calculated using an integer and a rational number. Let the 14 bits of the decimal part be `S=16,384` and the head width be `w=128`. The integer epsilon added to the variance is 268, so the divisor `d=floor(sqrt(variance))` is 16 or more. `||x||₂ < sqrt(w)(d+1)` from an existing exact RMSNorm integer expression. The upper bound of the norm that increases due to element-by-element rounding is `sqrt(w)`, and the upper bound after affine is `max(abs(gain))/S × ceil(sqrt(w)) × (S×17/16 + 1) + ceil(sqrt(w))`. This model's Q/K Norm has no bias. RoPE coefficient `c,s` recalculated 1,024 positions with the same libm and fixed-point rounding as the implementation, and the maximum of `c²+s²` was 268,458,457, less than or equal to `(S+1)²=268,468,225`. The norm upper bound after RoPE is obtained by multiplying the upper bound after affine by `(S+1)/S` and adding `ceil(sqrt(w))` for rounding down. When verifying the settings, check the actual public RoPE coefficient as an integer.

The product of the upper bound of Q and K was multiplied by the current score coefficient `1,448/S²` and rounded up. The maximum of all 28 layers is 268,389,620, the first layer. All are signed 32 bits. This upper bound assumes that the existing integer relationship between RMSNorm and RoPE is correctly constrained. A candidate that can save the cost of separately committing to show that the score falls within `i32` when directly connecting unrounded QK to Softmax's shift address, excess amount, and traditional rounding remainder. Even after replacement, the rounding remainder range, clamp conditions, connection of each evaluation value, and the condition that the expression does not cross the modulus of field are required. The existing 570.49 MiB is the capacity only for independent scores, and the speed and capacity required after replacement have not been measured. [RMSNorm integer expression](src/layers/norm.rs#L119) · [RoPE constant](src/weights.rs#L418)

#### Attention sparseness and alternative PCS data width

In the trace of the first head of Qwen3-0.6B, 1,024 tokens, and 1st layer, out of 524,800 valid cells, 127,248 cells (24.25%) have an output probability of zero. There are 2,011 cells (0.383%) where the output probability of Softmax, the table value for row sum, and the table value of the previous shift are all zero. Since the latter two are also used in the proof that determines the row shift, the range in which the entire Softmax can be made sparse cannot be determined just by the probability of zero. When assigning short numbers to different addresses in each tile, the weighted average number per cell is 15.75 bits (originally 18 bits), even excluding the dictionary itself. All observations are from this one head.

There are 235,110,400 valid causal attention cells in all layers. Just by expanding one cell to a 16-byte FP119, one column is 3.50 GiB, and three columns is 10.51 GiB. This exceeds the current BitZ total input of 8,448 MiB. The alternative PCS handles the integers before encoding in a small range and compares the evaluation of each packed integer, including constraining it to the original proof. The time budget for PCS on an actual machine is described in the previous section.

### Findings from rereading the proof path

- BitZ already records the output of the two residual additions of each layer as signed 32 bits. In Qwen3, the last residual of layer becomes the input of the next layer. We withdraw the estimate that we would commit an additional 24 MiB to separate layers. Even when using existing commits, it is necessary to design an evaluation request that connects both sides of the boundary to the same tensor, and how to take challenges for each interval. Currently, all layers are processed in reverse order on one transcript. [Record](src/models.rs#L196) · [Residual layout](src/models.rs#L430) · [Reverse order processing](src/models.rs#L505)
- Even in the path of writing to a file, compressed traces of all layers remain in RAM after the forward pass. Integer range proof data is recorded in a separate file and read in BitZ's first commit and repack before evaluation proof. Lookup addresses share the same array, but references on the BitZ side remain until evaluation proof. Even if reading is delayed only on the trace side, this address will not be released. [Compressed trace](src/models.rs#L281) · [BitZ files](src/protocol/opening.rs#L210) · [Address sharing](src/protocol/opening.rs#L482) · [Commit and repack](src/protocol/opening.rs#L1009)
- In CPU Norm, five Sumcheck columns retrieve values individually from the same cell. Even with Softmax, the score, address, two table values, and excess amount are drawn individually for each cell's tile position. Common CPU implementations read the original columns in the first round of evaluation and in the process that reflects the first challenge. You can consider a design that reads the same cells all at once. This effect is different from the reduction in data sent to range proof, and the time has not been measured. [Norm column](src/layers/norm.rs#L310) · [Softmax column](src/layers/softmax.rs#L333) · [CPU column scan](src/protocol/sumcheck.rs#L577)

- Attention also has a fanout-specific Sumcheck. The K and V claims shared by each KV head are each `combine`, and the input claim returned from the Q/K/V projection is also `combine` at the end. Qwen3-0.6B's 16 query head/8 KV head has 17 times in 1 layer, and 476 times in 28 layers. The final input confluence is a candidate that can be connected to Norm, which generated the input, since it can receive multiple claims. K/V merging requires integration of the previous operation into the proof. The number of times is a static tally, and the time saved has not been measured. [Confluence of Attention](src/layers/attention.rs#L621) · [Multiple claims of Norm](src/layers/norm.rs#L295)
- Common fixed-point processing puts both the remainder and the rounded output into BitZ. If the sum of products and remainder before rounding are constrained by the same evaluation point, and the integer range after rounding can be guaranteed by a public upper bound, etc., then it is a candidate for omitting the independent commit of the output after rounding. QK's score of 570.49 MiB is one use of this common processing. It is not possible to apply the same upper bound to all projections. [Rounding record and evaluation](src/layers/linear.rs#L74)

## CPU path rewritten within 6,500 lines

The measured implementation is `01c155a2b`. `src` excluding tests and vendored dependencies has 6,473 lines. M3 Pro 11 threads, Qwen3-0.6B real model weights top 2 layers, input A 1,024 tokens, last 4 positions Top-8. Fixed-point decimal part is 14 bits, BitZ is 512 rows, FP119. Generation time excludes weight loading and model building, but includes file output. The peak is the physical memory usage of macOS, which includes loading, generating, and validating weights.

| Implementation | proof generation | verification | proof size | peak physical memory |
|---|---:|---:|---:|---:|
| Old version (Metal for model and Lookup, CPU for BitZ) | 37.83 seconds | 3.59 seconds | 162,846,509 bytes | 2.95 GiB |
| Same old version (CPU) | 40.50 seconds | 3.57 seconds | 162,846,509 bytes | 2.92 GiB |
| After rewrite (CPU), try 1 | 37.55 seconds | 2.92 seconds | 149,498,871 bytes | 2.73 GiB |
| After rewrite (CPU), try 2 | 37.55 seconds | 2.94 seconds | 149,498,871 bytes | 2.62 GiB |

The ID and logit of Top-8 in the last four positions of the new and old matches all match. The breakdown of the new CPU path is: forward pass 3.78 to 3.84 seconds, first commit 1.17 to 1.19 seconds, model reverse order processing and Lookup, etc. 15.84 to 16.03 seconds (of which Lookup 4.91 to 5.06 seconds), BitZ evaluation proof and output 15.77 to 16.09 seconds. In the first rewrite, the same input took 57.79 seconds, and after updating the tiling of causal attention passed to BitZ, the fixed method multiplication of FP119, the parallelization of packs, and the way projections are grouped for the same input, it returned to the level of the previous version.

A total of 28 layers were generated and verified using the first 128 tokens of input A and the Top-8 at the last 4 positions. proof generation 68.38 seconds, verification 6.62 seconds, proof size 200,445,166 bytes, peak physical memory 2.93 GiB. Total 28 layers - Actual measurements after rewriting with 1,024 tokens have not been obtained.

### Duplication of data placement and evaluation after rewriting

- **You can save Attention Lookup addresses in one place.** Currently stores a 32-bit address in the layer trace, and stores the same address as a 6-digit one-hot (6x8 bit) in a separate witness file. Total 28 layers - If you statically count the causal tiles of 16 query heads, there are 1,024 tokens and 249,561,088 cells. The address part alone is currently 2.324 GiB, but if you pack the original 18 bits into one place, it will be 0.523 GiB. 9.023 GiB to 2.030 GiB for 2,048 tokens. In both cases, it is not the proof size or RAM value, but the amount of temporary data excluding the header. Since we will pass the same one-hot bit string as the current one to BitZ, we will compare the cost of redeployment and the difference between reading and writing. [Save address](src/lookup.rs#L61) · [Save layer trace](src/models.rs#L412)
- **The 64 MiB estimate for Lookup does not include the evaluation point weight array.** For a 512x512 tile, 6 digits, 10 Lookups, the weight array is 40 MiB. The digit array after binding the two coordinates is 60 MiB. If both remain concurrent, it will be about 100 MiB. By keeping the weight of the evaluation point as the product of two small tables and updating only the coefficients of the bound coordinates, you can avoid expansion while maintaining the Lookup formula and commit. This is a static calculation of array capacity. [Batch width](src/lookup.rs#L126) · [Array of weights](src/lookup.rs#L266) · [Column folding](src/fold.rs#L72)
- **In GQA's V projection, contractions of public weights overlap.** V evaluation on the context side of each KV head is already shared. In projection reduction, the public matrix is contracted for each request with a different token evaluation point even though the same V matrix and the same channel evaluation point. In Qwen3-0.6B, it can be shared by two requests for each KV head, and the sum of products of public weights of about 29.36 million terms in all 28 layers can be omitted on the proof side and the verification side, respectively. The degree, number of rounds, and evaluation request can be maintained. [Requirement of V](src/attention.rs#L345) · [contraction of public matrix](src/projection.rs#L141)
- **32 MiB is not enforced as upper bound for BitZ group.** Large slots are not divided, but are kept in dedicated groups, and their capacity is rounded to the power of 2. Qwen3-0.6B's MLP width of 3,072 is padded to 4,096. If you have 4,096 tokens and a 17-bit column, each column will be 34 MiB and will be promoted to a 64 MiB group. If we divide MLP into rectangles with a power of 2, as we use in Attention, we have 1,024 columns of padding and room to avoid expanding the group with a single slot. The cost of additional local evaluation and evaluation proof has not been measured. [MLP shape](src/mlp.rs#L239) · [Grouping into BitZ](src/advice.rs#L195)

### Top-K dot product and saving traces

- **The evaluation point of the hidden state and the inner product Sumcheck can be shared in the Top-K vocabulary section.** Currently, the evaluation point in the token direction is redrawn in each partition, the vocabulary's public weight is projected, and the hidden width Sumcheck is executed separately. Qwen3-0.6B's vocabulary of 151,936 words can be divided into 12 sections, with a maximum of 16,384 words. In a configuration where the last four positions of 1,024 tokens are one section, there are 10 rounds each, making a total of 120 rounds. Inner products of the same token partition can share evaluation points in the token direction. By subtracting the coefficient after fixing the evaluation and evaluation point of each lexical segment to the transcript, the projection of public weights can be combined into a random linear combination, and the inner product with the hidden state can be reduced in 10 rounds. The cost of reading range checking and public weights for each lexical segment remains. In designs that share the same evaluation point, the number of hidden state evaluation requests passed to the next layer can be reduced from 12 to 1. [Top-K reduction ](src/top_k.rs#L171) · [Dot product Sumcheck](src/channel.rs#L166)
- **Attention rounding remainder also has duplicate storage.** Softmax fills the remainder of QK sum of products into advice in units of tiles, and then also saves all `n × n` for each head as a `u32` array in the layer trace for reverse order Sumcheck. This array also includes positions that are not used in causal masks. With all 28 layers and 16 heads of Qwen3-0.6B, the payload of duplicate arrays alone is 1.75 GiB for 1,024 tokens and 7.00 GiB for 2,048 tokens. Since Advice is already mapped as read-only at commit time, you can extract as much from the current pack format as you need to Sumcheck the tiles, saving the extra file writing and rereading while preserving the proof relationships and BitZ input. This value represents the temporary file capacity. In reverse order, the trace of the target layer is read. Deployment costs from pack format have not been measured. Rounding for linear layers also uses the same conservation method. [Softmax remainder](src/softmax.rs#L194) · [Rounding remainder](src/rounding.rs#L50) · [Advice reading](src/advice.rs#L226)
- **The output of layer can be used for 2 layers even in reverse order.** Currently, immediately after writing a layer trace to disk, the values to be passed to the next layer are copied to another heap array, and the values for all layers are retained. Qwen3-0.6B has a total of 28 layers and 1,024 tokens, so the copy value alone is 112 MiB. Forward pass uses the previous output, and reverse order uses the current layer trace and the output of the previous layer. If you make it possible to read the output of each layer file first, you can proceed by simply reading two layers in advance and exchanging them. Once the reverse order and lookup are complete, the layer trace can be released and there is no need to keep it open until BitZ's evaluation proof is completed. [Save layer](src/models.rs#L412) · [Reference in reverse order](src/models.rs#L452) · [Start position of evaluation proof](src/models.rs#L924)
- **RoPE initialization is adjusted to the number of requested tokens.** Qwen3-0.6B calculates the sin/cos of a maximum context of 40,960 positions when the model is first built, and passes the first 1,024 positions for a 1,024-token model. With a head width of 128, the entire table is 20 MiB, and 1,024 positions are 0.5 MiB. You can calculate and reuse the required range. The Softmax and RoPE public tables also refer to the same array in all layers, so instead of hashing the contents for each layer when creating a model digest, you can obtain the table digest once and refer to it from each layer. This is the cost of building the model and is outside the measurement range of existing generation and verification. [RoPE and Softmax table sharing](src/weights.rs#L434) · [Model digest](src/models.rs#L565)

### Compressed witness sharing and Top-K dot product aggregation

Implementation is `7747c55b3`. Lookup addresses are packed only once, and the one-hot sequence passed to BitZ is generated from the original address. Softmax and linear layer rounding remainder reads committed compressed data and unduplicates layer traces. Lookup's evaluation weight is the product of two small fold arrays. The Top-K of the same token partition is combined into one inner product Sumcheck, and the same public weight and evaluation point contraction are reused in V projection. A layer trace that uses disk is closed when reverse order processing is completed. RoPE rounds up the requested length to the next power of 2 and caches it.

The measurements are M3 Pro's 11 threads, Qwen3-0.6B's actual weight and input A, and the last 4 positions of Top-8. Fractional part 14 bits, BitZ is 512 rows, FP119. Loading weights and building models are excluded from generation and verification time. The comparison source is the measurement of `01c155a2b`. Generation time includes file output.

| Conditions | Generation before → after | Verification before → after | Peak physical memory before → after | proof data after |
|---|---:|---:|---:|---:|
| First 2 layers, 1,024 tokens | 37.55 → 37.41 seconds | 2.92 → 2.93 seconds | 2.73 → 2.59 GiB | 149,494,138 bytes |
| Total 28 layers, 128 tokens | 68.38 → 66.92 seconds | 6.62 → 6.23 seconds | 2.93 → 3.04 GiB | 200,448,260 bytes |
| Total 28 layers, 1,024 tokens | 537.80 seconds | 30.13 seconds | 3.53 GiB | 2,136,602,233 bytes |

The start of measurement for the first two layers overlapped with the end of the verification of another trial. The ID and logit of Top-8 of the first 2 layers and all 28 layers and 128 tokens matched the comparison source. We tested the commitment match between one-hot columns generated from compressed addresses and explicit one-hot columns. MLP tiling is not included in this change as it would result in an additional evaluation request.

A total of 28 layers and 1,024 tokens were successfully generated and verified from files. The corresponding measurement before the change has not been obtained. The breakdown of generation is forward pass 75.48 seconds, commit 22.41 seconds, reverse order and Lookup total 212.72 seconds (of which Lookup 65.39 seconds), BitZ evaluation proof and write out 219.29 seconds, and other 7.89 seconds. Evaluation proof and writing accounted for 40.8% of the generation. The maximum RSS for macOS is 6.76 GiB. The maximum capacity observed for temporary files that are opened at 2-second intervals is 14.10 GiB, with the majority being compressed witness 6.30 GiB and layer trace 7.80 GiB. The layer trace was closed before entering BitZ's evaluation proof.

### Experiments with compression GKR and causal Softmax for 2x speed

The standard code is `c3592c88e`. M3 Pro, Rayon 11 threads, Qwen3-0.6B real model weights, 1,024 tokens in input A, Top-8 in last 4 positions. All proof runs were verified from files. Changes for measurement have not been incorporated into the implementation.

| Comparison of first 2 layers | Before change | After change |
|---|---:|---:|
| GKR bottom layer 1st round, 17 groups. Aggregate weights for each of 16 nibbles on CPU | 1.505 seconds | 1.244 seconds |
| Overall proof generation with above changes | 34.70 seconds | 34.33 seconds |
| Causal Softmax Sumcheck 32 heads. Skip positions with zero contribution at both ends during row binding | 2.840 seconds | 2.578 seconds |
| Overall proof generation with above changes | 34.78 seconds | 34.04 seconds |

Each row is one comparison. In both changes, the SHA-256 of the proof file matched `c135499d3e0a972f5832ba2ad7a7f3ce501ac87bf201bd52b0528ba55f020490`. Causal Softmax skips columns that are zero across all bound rows in row dimension rounds. Rounding of column dimension and folding of witness remain the same. This is not an evaluation method that proofs squares as sparse tiles. [Softmax relational expression](src/softmax.rs#L298)

For the Metal prototype, we input the actual compressed bit string, evaluation point weight, and round value issued by the CPU from the first 32 MiB BitZ group of the first two layers. Arithmetic on the GKR side is binary `GF(2^128)`. Read nibbles for each thread group and aggregate the same key weights with XOR. The first round is a 4-bit key, the second round is an 8-bit key using nibble pairs. The remaining sum of products is executed on the CPU. In the second round, changing the binary field multiplication on the CPU side to PMULL reduced the time from 12.09 ms to 5.44 ms.

| Bottom layer - Same 32 MiB group | Number of positions passed to GPU | Metal execution | Includes copy, synchronization, and CPU final tally |
|---|---:|---:|---:|
| 1st round | 67,108,864 | 2.81 ms | 5.32 ms |
| 2nd round | 33,554,432 | 2.36 ms | 5.44 ms |

Median value of 5 times after warm-up, with each round processing 16,384 positions and 64 threads. In both rounds, the two body elements sent completely matched the CPU values. Pre-construction of evaluation points and coefficients is not timed. Integration into the entire BitZ and remaining rounds are unmeasured. [Compression round](vendor/world-bitz/gkr/src/bounded.rs#L187) · [2nd round CPU aggregation](vendor/world-bitz/gkr/src/bounded.rs#L382)

We also calculated the BitZ group arrangement when the Lookup address is separated by 2 bits and the bit representing zero at each separation is omitted. In the first 2 layers, the Lookup column goes from 150 MiB to 84.38 MiB, the capacity after padding passed to BitZ goes from 544 MiB to 480 MiB, and the number of groups goes from 17 to 15. With a total of 28 layers, the capacity passed to BitZ will go from 7.594 GiB to 6.688 GiB, and the number of groups will go from 243 to 214. With 18-bit addresses, the number of concurrent partitions increases from 6 to 9. A check is required to ensure that the omitted bit is 0 or 1, and the Lookup proof cost is not included in this estimate.

#### Total 28 layers, 1,024 token standard profile

Only timekeeping was added to the current CPU route. Generation 519.78 seconds, verification 30.21 seconds, proof 2,136,602,233 bytes. Top-8 matched the previous measurement for all layers. Peak physical memory 3.46 GiB, maximum RSS 6.82 GiB. Maximum observed capacity of temporary file is 14.10 GiB.

| Section | Time | Breakdown |
|---|---:|---|
| forward pass | 64.05 seconds | projection 16.26 seconds, Softmax preparation 10.10 seconds |
| First commit | 21.05 seconds | |
| reverse order, Lookup | 211.17 seconds | Attention 103.31 seconds (including Softmax Sumcheck 38.94 seconds), MLP 17.81 seconds, Lookup 65.78 seconds |
| BitZ evaluation proof and export | 215.56 seconds | GKR 144.94 seconds, binary side PCS evaluation proof 20.47 seconds, recommitment 23.27 seconds, row dimension evaluation reduction 42.22 seconds |
| Others | 7.94 seconds | |

Each item of BitZ is the total of the interval for each group, and because it runs in parallel, it cannot be simply added to the wall clock time of the parent interval. Of the 144.94 seconds of GKR, 87.55 seconds were spent calculating the round sum from the compressed input. The first round of the bottom layer took 22.67 seconds. The CPU time for the second round is not counted separately. Even if all compressed round sums were made free of charge, the upper bound of the overall reduction would be approximately 88 seconds. If 9.2% of the prototype that skips the zero position of the causal mask is applied to Softmax Sumcheck for all layers, the reduction is expected to be approximately 3.6 seconds.

#### Evaluations to share in the next design

- Causal Attention groups existing tiles into a set of the same shape. Proof the evaluation of `P × V`, Softmax cell condition, and two row sums concurrently on the tile. Use masks only on diagonal tiles. Row-by-row inspection is performed on the row sum, which is the sum of contributions from all tiles. V is first contracted in the output channel and shared by heads that refer to the same V in GQA.
- At the end of QK, the tile's local row/column evaluation point is shared for each shape. After fixing the score evaluation of each tile, we draw independent multilinear evaluation points for public block rows and columns. Since the coefficient can be the product of the row coefficient and the column coefficient, if the allowed column blocks are consecutive, an interval sum on the K side can be created, and the reduction of the inner product of Q and K can be summarized for each shape. Causal masks within diagonal tiles are handled separately. This is a plan to avoid the burden of creating an independent inner product proof for each tile, and includes verification including the evaluation point at the end and the soundness budget required for mixing.
- For candidates whose Lookup address is committed to 18 bits, the current equality weight can be reproduced as a product of 18 bits. Multiplying the cell evaluation by equal weight gives degree 19 in direct construction. The current six 3-bit separators are degree 7. Previous attempts with bit strings also made Lookup slow. The reduction of the evaluation point is divided into small product trees, and the internal product is passed as an evaluation request to each stage of Sumcheck to compare the proposals. If an intermediate product is committed, its capacity is also included. The current method, which restores omitted bits in 2-bit increments, and the 18-bit method are compared with the same table lookup from Lookup to BitZ's evaluation proof.
- After the third round of BitZ, we take advantage of the fact that once bound leaves become affine combinations of bits. The product of two leaves requires a weighted sum of the products of the individual bits and the left and right bit pairs. Bit pairs are ANDed, weights are XORed on the GPU, and then multiplied by a small number of coefficients on the CPU. A histogram using combinations of all nibbles as keys grows rapidly as the number of bound coordinates increases. Since the number of aggregate terms increases with the number of bindings in the bit pair method as well, the switching position to a dense route is compared in real groups.

An example of a time distribution that halves the standard 520 seconds is 90 seconds for BitZ, 65 seconds for Attention and Lookup, and 105 seconds remaining. Currently, they are 216 seconds, 169 seconds, and 135 seconds, respectively. This allocation is not a prediction. If BitZ and Attention/Lookup are both doubled, and all other costs are the same, it will take about 327 seconds (5 minutes 27 seconds).

#### Comparison of causal tile fusion and QK reduction

M3 Pro's 11 threads, Qwen3-0.6B's real model weights top 1 layer. Decimal part 14 bits, BitZ is 512 rows, FP119. 1,024 tokens are input A, 2,048 tokens are Japanese input. We passed the same token sequence for all configurations at each token count, including the last 4 positions of Top-8. Generation includes writing to a file. Loading weights and building the model are not timed. Each row is one comparison.

| Number of tokens | Configuration | Generation | reverse order Attention | Sumcheck on tiles | QK reduction | Verification |
|---:|---|---:|---:|---:|---:|---:|
| 1,024 | Current | 18.28 seconds | 3.45 seconds | | | 1.89 seconds |
| 1,024 | Fuse within tiles, QK reduction for each tile | 25.05 seconds | 9.87 seconds | 1.57 seconds | 2.12 seconds | 3.64 seconds |
| 1,024 | Aggregation within tiles, QK reduction also aggregation | 21.21 seconds | 6.35 seconds | 1.62 seconds | 0.51 seconds | 2.27 seconds |
| 2,048 | Current | 46.72 seconds | 9.56 seconds | | | 3.27 seconds |
| 2,048 | Fuse within tiles, QK reduction for each tile | 71.30 seconds | 30.53 seconds | 3.94 seconds | 4.48 seconds | 10.50 seconds |
| 2,048 | Aggregation within tiles, QK reduction also aggregation | 55.05 seconds | 16.71 seconds | 3.96 seconds | 0.65 seconds | 4.06 seconds |

The number of tiles per head is 31 and 66. When aggregating with diagonal treatment and tile size, both QK reductions result in 5 groups. There are 4 fused Sumchecks in size, 60 rounds per head. The current `P × V` and Softmax have a total of 30 rounds with 1,024 tokens and 33 rounds with 2,048 tokens. In the tile method, the number of V evaluation requests increases to 23 and 47 per head, so costs remain for subsequent calculations.

Evaluation requests for all heads that use the same V in GQA share a common evaluation point in the channel direction, so they can be combined into one evaluation request per KV head using the inner product Sumcheck in the token direction only. Adding this method and the method of adjusting Sumcheck's parallel split according to column count to the combined version, generation time is 17.86 seconds with 1,024 tokens and verification time is 2.14 seconds, and generation time is 44.12 seconds with 2,048 tokens and verification time is 3.91 seconds. Reverse order attention is 3.52 seconds and 6.94 seconds. A trial of 1,024 tokens, which also included an additional aggregation Sumcheck in the Q/K evaluation request, took 18.31 seconds to generate. A trial in which only V aggregation was added to the current attention took 18.30 seconds and 45.44 seconds for generation, and 1.96 seconds and 3.36 seconds for verification.

#### Parallel partitioning of Sumcheck adopted

In the current proof method, the amount of scanning in a round is determined by the product of the row dimension length and column count, and if the amount of work is large, it is divided into smaller pieces and processed in parallel. Effective for lookups with many columns even in short rounds.

| Number of tokens | Generation before → after | Lookup before → after | Verification before → after |
|---:|---:|---:|---:|
| 1,024 | 18.26 → 17.33 seconds | 2.53 → 1.85 seconds | 1.90 → 1.92 seconds |
| 2,048 | 47.01 → 45.26 seconds | 6.61 → 5.47 seconds | 3.36 → 3.32 seconds |

For each input, the SHA-256 of the proof file matched before and after. The tile fusion prototype was slow at 1,024 tokens compared to a configuration with the same parallel split in the current path, and at 2,048 tokens, generation was about 1.14 seconds faster but verification increased by about 0.60 seconds. Evaluation request - Tile fusion has been postponed due to the increase in the number of rounds and amount of code.

The code adopted is `95cf1f2e5`. With the same actual weight, token sequence, and number of threads as the standard profile including 28 layers, 1,024 tokens, and Top-8, generation time was 519.78 → 507.02 seconds (2.5% reduction), and verification time was 30.21 → 30.17 seconds. Lookup took 65.78 → 49.23 seconds, the entire reverse order process took 211.17 → 194.09 seconds, and BitZ evaluation proof and writing took 215.56 → 220.46 seconds. Top-8 and proof size match, and verification from the file was successful. The peak physical memory is 3.47 GiB, and the maximum observed temporary file capacity is 14.10 GiB. The main implementation is 6,700 lines (9 lines more) excluding tests and vendored dependencies. 17 unit/integration tests in Crate were successful.

#### Actual measurement of 27-bit Lookup address

First 1 layer of real model weights of Qwen3-0.6B, Rayon 11 thread of M3 Pro, 512 rows, FP119, decimal part 14 bit. 1,024 tokens are input A, 2,048 tokens are Japanese input. Use the same token for each series and include the last 4 positions of Top-8 and file output. Each configuration was measured once.

Divide the 18-bit address into 9 pieces of 2 bits each, and commit the 3 bits corresponding to the non-zero choices in each segment to BitZ. Let the sum of 3 bits be `t`, reduce `t(t-1)=0` to a random evaluation point, and constrain the implicit zero option `1-t`. The delimiter evaluation for drawing a table uses 4 weights, and the evaluation request for BitZ uses 3 weights minus the weight corresponding to zero. This test compared the configuration to be included in the existing table lookup Sumcheck and the configuration to include another degree 3 Sumcheck.

| Number of tokens | Configuration | Group | BitZ input | Lookup | BitZ evaluation proof/output | proof generation | verification |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1,024 | Current 48 bit | 9 pieces | 288 MiB | 1.90 seconds | 7.79 seconds | 17.69 seconds | 1.92 seconds |
| 1,024 | 27-bit, integrated inspection | 8 pieces | 256 MiB | 6.21 seconds | 10.45 seconds | 25.03 seconds | 1.88 seconds |
| 1,024 | 27 bits, separated inspection | 8 pieces | 256 MiB | 5.15 seconds | 7.01 seconds | 20.36 seconds | 1.89 seconds |
| 2,048 | Current 48-bit | 24 pieces | 736.5 MiB | 5.11 seconds | 20.50 seconds | 44.99 seconds | 3.35 seconds |
| 2,048 | 27-bit, integrated inspection | 20 pieces | 640 MiB | 18.15 seconds | 20.16 seconds | 57.53 seconds | 3.17 seconds |
| 2,048 | 27 bits, separate inspection | 20 pieces | 640 MiB | 14.35 seconds | 19.84 seconds | 53.58 seconds | 3.21 seconds |

The proof was verified in all configurations, and the Top-8 ID and logit matched for each input. It also passed six existing proof tests, including fractional tiles and encoders, for both integration and separation. The separate proof size for 1,024 and 2,048 tokens is 79,134,775 → 70,517,403 bytes and 202,284,798 → 176,018,602 bytes, respectively. Generation increased by 15.1% and 19.1%, respectively.

In the isolated version with 2,048 tokens, Sumcheck to connect addresses took 4.38 → 8.06 seconds, and a separate check to ensure implicit choices took 3.96 seconds. Since the number of delimiters increases from 6 to 9, the number of addresses will increase even just by linking addresses. Evaluation proof of BitZ - Output was 0.66 seconds shorter. Prioritizing generation time, we did not use the 27-bit method this time and removed the prototype code.

- **The difference cannot be closed even if only the omitted options are checked faster.** Even if you subtract all 3.96 seconds from this test from the 2,048-token isolate, the generation still takes 49.61 seconds, which is 4.62 seconds longer than the current 44.99 seconds. Address reduction, which has become heavier due to the increased number of delimiters, also needs to be reviewed.
- **The next plan to compress addresses is to evaluate by summing up the steps from Lookup's reduction to BitZ's evaluation proof/writing.** This time, the BitZ input was reduced by 96.5 MiB and the proof size was reduced by about 13%, while the total time increased from 25.61 seconds to 34.19 seconds. If we were to reconsider the 18-bit system, we would need a design that reduces address reduction itself, in addition to a structure that uses finer delimiters to prove the same product.

#### Arrays that remained after rereading the current code

Estimate from code of `41a5b4dcc`. Assuming Qwen3-0.6B, 1,024 tokens, 28 layers in total. The capacity is the value of the array main implementation. In the actual measurement for all layers, the entire layer trace was 7.80 GiB. The impact on execution time and peak memory has not been measured.

- In gated MLP, even after the activation result is used for the product, it remains in `Activated.output` and is written to the layer trace. Since the reverse order proof uses the stored product and gate input, there is no need to store the array of activation results. The intermediate width is 3,072 and the total for all layers is 336 MiB. [MLP](src/mlp.rs#L237)
- Attention saves both the `P × V` output for each head and the concatenated output. 16 heads, head width 128, total connection for all layers is 224 MiB. The concatenation result is used for the output projection of the forward pass, and the proof of the reverse order can be reconstructed by only the necessary layers or evaluated from the output of each head. [Attention](src/attention.rs#L299)
- Softmax saves the differences that exceed the upper bound of the table in `Advice` for each tile, and for heads with even one non-zero difference, the same value is also saved in the layer trace as a `i64` array of `n × n`. If you read the corresponding `Advice` from the causal tile in reverse order, you can omit storing the square array. 8 MiB per applicable head for 1,024 tokens and 32 MiB for 2,048 tokens. The number of applicable heads has not been counted. The cost of reading compressed data as is is compared to first decompressing it in units of tiles. [Softmax](src/softmax.rs#L160)
- MLP activation proof uses equation coefficients created from evaluation points and random test points, both of which are arrayed for all cells. The current `Column::equality` has the same coefficients as a product of two small arrays and avoids expansion when binding. Norm's `position` also creates similar coefficients as a product, but is expanded in the first binding to be passed to `Column::source`. Use the existing `Column::Product` as a candidate. Compare both memory and generation time since reading the coefficients requires more field multiplication. [MLP](src/mlp.rs#L174) · [Norm](src/norm.rs#L472) · [Fold](src/fold.rs#L42)

#### Integer range to avoid committing intermediate tensors

The public upper bound of all 28 layers was calculated by converting the existing BF16 real model weightss of Qwen3-0.6B into integers using the same 14-bit fixed point as the loader, with the nearest and middle points on the side far from zero. No token sequences or execution traces are used. RMSNorm's `epsilon` is 268, and the divisor `d` is 16 or more. For a row of width 1,024, the 2-norm of the normalized integer quotient vector `q` is less than or equal to `32 × (ceil(16384 × 17 / 16) + 1) = 557088`. Create `v_j = ceil(|w_j*g_j| / 16384)` from the projection weight line `w` and each channel's gain `g`, and suppress the absolute value of the unbiased output from above with `ceil((557088 × ceil(||v||₂) + Σ|w_j|) / 16384)`. The 28th layer gate has a maximum of 55,713,121, and the maximum of all up and V layers is 41,054,628 and 14,974,997. The upper bound is sufficient for the range of the gate's rounding result. Even if up and V fall within the upper bound, it is necessary to separately guarantee the integer nature of the rounding result. [Normalization integer expression](src/norm.rs#L183) · [Projection rounding](src/projection.rs#L151)

- The gate output can be restored as an integer from the sign constrained by SiLU, the Lookup address, and the excess amount. Compare their current upper bound with the modulus of FP119 and show that the unrounded sum of products and `S*x+remainder` are equal as integers. Combined with the guarantee of `i32` due to public upper bound, the design allows you to pass the gate output using the existing Sumcheck chain and remove the range column of the projection output. The gate output proof code is unchanged. [SiLU integer relationship](src/mlp.rs#L140)
- In the method of sequentially adding the absolute value upper bound of the attention output and MLP output of all layers from embedding to each component of the residual, the final layer of 1,024 tokens expanded to approximately 3.14 × 10¹¹. This is upper bound and does not represent the actual maximum residual value. For attention, `T_out ≤ T_sum/256+1` was used, and the upper bound of each MLP gate and up component was multiplied independently. This is insufficient as a basis for uncommitting the residuals.
- Each residual of Qwen3 is input to RMSNorm immediately after. If we constrain both terms of residual addition to integers and then impose `var < 2^52` on the existing row statistics `var`, the result will be `Σ x_j² = 1024*(var-epsilon)+vr < 2^62` for a width of 1,024. Since `|x_j| < 2^31` of each residual follows, the range proof for each cell can be replaced by the existing range proof for each row. The fact that the equation is raised to integers in FP119 can be shown by the fact that both terms of the addition are `i32` and the line width is 1,024. This is a stronger condition than any line that fits in `i32`, and the conditions that hold true in actual traces and can be adopted without narrowing the allowable input have not yet been evaluated. LayerNorm uses a centered sum of squares, so this argument cannot be applied directly. [RMSNorm sum of squares](src/norm.rs#L344) · [Existing row statistics range](src/norm.rs#L404)

#### Estimated group layout without gate and residual columns

Real weight of Qwen3-0.6B, total 28 layers, 14 bits of fractional part, 1,024 tokens of input A, same as reference measurement, Top-8 in the last 4 positions. We recorded the actual bit width for each column using the current forward pass and rearranged it using the current rules of 512 rows, FP119, and a maximum of 32 MiB. The measurement code was included only in the temporary build, and writing to the witness and layer temporary files and proof generation and verification were omitted.

| Placement | BitZ input after padding | Number of groups | Simple conversion of generation time | Trial calculation of proof size |
|---|---:|---:|---:|---:|
| Current | 7,776 MiB | 243 | 507 seconds (standard actual measurement) | 1.99 GiB (standard actual measurement) |
| Remove gate output | 7,492 MiB | 235 | Approx. 498 seconds | Approx. 1.92 GiB |
| Remove gate output and residual | 7,304 MiB | 229 | Approx. 492 seconds | Approx. 1.87 GiB |

The 28 columns of gates are 18-24 bits, totaling 271.50 MiB, and the 56 columns of residuals are 17-28 bits, totaling 189.625 MiB. The variance of RMSNorm, which receives residuals, was 44 bits or less for all rows, and no rows exceeded the 52-bit condition. Observation of input A only. As for the time, only the initial commit of the standard and BitZ's evaluation proof - approximately 241 seconds of writing were converted proportionally to the capacity after padding. The proof size is calculated by subtracting the 16-byte folding value reduction for columns sent every 512 rows of BitZ. Processing of exception rows, frequency with different inputs, effect on peak memory, and reduction of range columns of `up`, `V`, and RoPE are not included in the estimate. [Standard measurement] (#Standard profile for all 28 layers 1024 tokens)

#### FlashProve intermediate tensor and rounding

- FlashProve packs and commits the segment's intermediate tensor. FFN's `up`, activation output, Norm output, and intra-group residuals go into `af`, etc., and Q/K/V and Attention output go into `qa`. The group boundary residual `xbO` is referenced by the next group. Do not commit the same array again in the next group. [FFN array](https://github.com/anthropics/FlashProve/blob/main/docs/format/11-2-feed-forward-segment.md#L34-L62) · [Attention input and output](https://github.com/anthropics/FlashProve/blob/main/docs/format/11-3-attention-segment.md#L23-L36)
- For right shift rounding, proof the range `A + 2^(k-1) - 2^k Q` with Lookup. The remainder is not committed separately in the part with digit format `h=0` in `k ≤ 16`. `h=1,2` retains the upper digits of remainder. The quotient of the attention output projection and MLP down is expressed as the difference between adjacent committed residuals `Q = residual_next - residual_prev`, so there is no need for a column dedicated to the projection output. When bringing this method to Atlas, the condition is that the residual can be constrained with a Sumcheck chain and the difference can be determined as an integer. If you want to transfer the formula for rounding up the midpoint in FlashProve to rounding down in Atlas, do not add `2^(k-1)`. [Lookup for rounding](https://github.com/anthropics/FlashProve/blob/main/docs/format/11-2-feed-forward-segment.md#L599-L620) · [Check for public upper bound](https://github.com/anthropics/FlashProve/blob/main/verifier/src/cp_verify.cpp#L1451-L1479)
- The element product `hh` of MLP activation and `up` is not committed and is used directly in the down sum of products. Q/K projection is also included in RoPE's sum of products and then rounded. Atlas rounds between these, so when performing the same fusion, we distinguish between a method that leaves the current rounding in the proof and a method that changes the integer arithmetic of the model. [FlashProve integer operations] (https://github.com/anthropics/FlashProve/blob/main/docs/format/11-2-feed-forward-segment.md#L331-L359)

#### Comparison of prototype with intermediate commit removed and lower digits

The columns corresponding to the intermediate tensors were individually aggregated using Qwen3-0.6B's real model weights, 14-bit fractional part, 512 rows, FP119, 1,024 tokens of input A, 28 layers in total, and the forward pass of Top-8 in the last 4 positions. Gate 271.50 MiB, residual 189.63 MiB, Norm output 354.11 MiB, `P × V` output 122.16 MiB, MLP element product 289.00 MiB, other linear projection and RoPE outputs 879.25 MiB. Approximately 2,106 MiB in total. The QK score is not separately committed in this configuration. If all relevant columns are removed and padded using the same procedure as the current method, the BitZ input after padding will be 7,776 to 5,664 MiB, 243 to 177 groups. Approximately 27% reduction before adding alternative proof. Proportional conversion of about 241 seconds related to BitZ from the standard 507 seconds reduces the time by about 66 seconds, and the proof size is about 1.47 GiB. The omission of all columns is an estimate of the placement, not an actual measurement that combines alternative proofs.

From the embedding of the first 64 tokens of input A, we extracted the integer operations of RMSNorm and V projection in the first layer. The idea is to replace both inputs with the representative of the modulus `S=2^14` to create a sum of products `L`, and use the quotient `c` of `L=S*c+r` as an additional witness. remainder `r` matched the remainder of the original integer sum of products in all cells.

| Target | Bit width of output during commit | Quotient using non-negative lower digits `c` | Quotient using signed lower digits `c` |
|---|---:|---:|---:|
| Product of the first layer RMSNorm with the last gain | 17 | 14 | 13 |
| 1st layer V projection | 16 | 23 | 16 |

The signed representative is `[-S/2,S/2)`. The value of each column is the width that will fit all 65,536 target cells. V projection requires a witness with the same width as the original output, even if signed, and the amount of commits will not be reduced before an additional Sumcheck. This comparison covers the calculation of the witness and the aggregation of the width, and does not measure the time of lower digit authentication or Sumcheck.

Comparison was made using the first 2 layers with the same real model weights + final RMSNorm, the first 512 tokens of input A, Top-8 at the last 4 positions, 11 threads of M3 Pro, and the output route to the file. The configuration that removes the gate restricts the gate output on the SiLU side and limits it to the actual model weights of Qwen3 that calculated the public upper bound above. The configuration that removes residuals is a prototype that limits the variance of RMSNorm with a width of 1,024 to 52 bits, and does not include exception handling to maintain the original input range. The ID and logit of Top-8 matched in all trials, and verification from the file was successful. Weight reading was not included in the time, and physical memory was measured for the entire process.

| Configuration | Generation (Seconds) | Verification (Seconds) | Proof Size (Bytes) | Peak Physical Memory (GiB) |
|---|---:|---:|---:|---:|
| Current | 17.29 / 17.00 | 1.82 / 1.82 | 64,113,571 | 2.90 / 3.02 |
| Remove gate | 15.18 | 1.84 | 61,708,268 | 2.97 |
| Remove residual | 16.85 | 1.79 | 61,710,733 | 2.97 |
| Remove both | 15.20 / 15.26 | 1.80 / 1.80 | 61,710,111 | 2.90 / 2.94 |

At this scale, the generation time when both gates are removed is about 11% shorter, which is about the same as the result when only the gates are removed. The proof size and peak physical memory were also similar. It is not used for extrapolation to the speed of 1,024 tokens and 28 layers in total. Prototype code is not included.

#### Omitting gate output and changing Softmax proof

In `45804c67b`, the gate output of the decoder whose range can be guaranteed from the upper bound and projection weights of public RMSNorm is constrained by the existing integer relationship of SiLU and omitted from BitZ. The activation result of gated MLP is not saved to the trace after creating the element product, and Softmax's row shift binary search is aborted when the row sum exceeds the upper bound. The row sum of the confirmed shift is calculated using the same formula as before. In `cb14913b7`, the score column and shift column were removed from the Sumcheck of all Softmax cells, and the masked shift was constrained by the inner product of only the row dimension.

First 2 layers + final RMSNorm, Qwen3-0.6B, 14-bit decimal part, 11 threads of M3 Pro, Top-8 in the last 4 positions. 1,024 tokens are input A, 2,048 tokens are input A connected twice. Comparing standards `f22abc680` and `45804c67b`, Top-8 matched in all configurations and verification was successful. Proof generation time excludes weight loading and model building. The time difference is for reference only because another compilation overlapped on the standard side of 2,048 tokens.

| Token Count | Configuration | Generation | Verification | Proof Size | Peak Physical Memory |
|---:|---|---:|---:|---:|---:|
| 1,024 | Standard | 33.63 seconds | 2.92 seconds | 149,494,138 bytes | 3.00 GiB |
| 1,024 | Change gate and forward pass | 33.56 seconds | 2.87 seconds | 145,263,485 bytes | 2.99 GiB |
| 2,048 | Standard | 92.51 seconds | 5.72 seconds | 395,178,571 bytes | 2.79 GiB |
| 2,048 | Change gate and forward pass | 84.72 seconds | 5.60 seconds | 386,406,590 bytes | 3.03 GiB |

Total 28 layers, 1,024 tokens, Top-8 in the last 4 positions was generated by `cb14913b7` in 490.49 seconds, verified in 29.44 seconds, proof 2,059,270,900 bytes, peak physical memory 3.49 GiB, maximum RSS 5.92 GiB. Verification from the file was successful. BitZ is 7,492 MiB in 235 groups. The comparison source is the previous execution of the same machine and input A, and the remeasurement of all layers on the day is once after the change. It is 16.53 seconds (3.3%) shorter than the previous 507.02 seconds, and the proof is 73.75 MiB smaller. The SHA-256 obtained by removing the trailing newline from the `TOP ` line that outputs the changed Top-8 in Rust's debug format is `50eede4e1e916fe95b043dd0aa44cdba2e696a31e886e00b5ec68057323feff8`. The Top-8 before the change for all layers was not compared on the same day.

| Generation breakdown of all 28 layers | Time |
|---|---:|
| forward pass | 57.79 seconds |
| First commit | 19.77 seconds |
| reverse order proof and Lookup | 188.50 seconds (including Lookup 47.31 seconds) |
| BitZ evaluation proof and export | 216.22 seconds |
| Others | 8.21 seconds |

The effect of reducing the Softmax score to the row dimension is not separated from the changes in gates and forward passes in this total of all layers. The current method was used for the integer range for all inputs of residuals, rounding of `up`, `V`, and RoPE, integration of Softmax table intervals, and difference between Norm's remainder and divisor.

### Sharing scans with BitZ pack and row dimension evaluation

For one-hot digits in the same group, the original Lookup address is read only once, and the repack also creates a row dimension evaluation from that value. Requests with the same row evaluation point are added before Sumcheck. The range witness with zero bit width is zero from the beginning, so scanning is omitted.

Before change: `8d2234b66`. Real weight of Qwen3-0.6B, first 2 layers + final RMSNorm, 1,024 tokens of input A, Top-8 in the last 4 positions, 14-bit fractional part, M3 Pro Rayon 11 thread, 512 rows, FP119. Both configurations were measured once in sequence using the same test build settings. Generation includes file output and excludes weight loading and model building.

| Item | Before change | After change |
|---|---:|---:|
| Total generation | 33.7456 seconds | 32.4680 seconds |
| First commit | 1.1122 seconds | 0.8966 seconds |
| BitZ evaluation proof and export | 15.0342 seconds | 14.2307 seconds |
| Verification | 2.8447 seconds | 2.8296 seconds |
| Peak Physical Memory | 2.59 GiB | 2.62 GiB |

Both files were successfully verified. The proof size is 145,280,334 bytes and SHA-256 is `9932bc94cec7aa4c0d6b018abc4724abe317f681cd1f711969e71d7c0e8b29d6` for both. The execution time of all 28 layers and the effect of each change alone were not measured in this comparison.

### Attention's Sumcheck integration and BitZ's Metal aggregation

The row dimension contraction of the probability table that was input to `P × V` was integrated into Softmax's Sumcheck. Using the product of the row evaluation weight and V with the output channel direction fixed as a coefficient, create an evaluation request for V at the same point as Softmax. In BitZ, a total of nibble pairs commonly used by the first two rounds of the bottom layer is created once in Metal. In the first round, pairwise marginal sums are used, and the formula for the next round is calculated by the CPU.

The comparison source is `68ef065f1`. Real weight of Qwen3-0.6B, M3 Pro, 11 threads, 14-bit fractional part, 512 rows, FP119, Top-8 in the last 4 positions. 1,024 tokens are input A, first 2 layers + final RMSNorm. 2,048 tokens concatenate input A twice, first 1 layer + final RMSNorm. Each line was measured once in turn and the file output was included in the generation. Loading the model and weights is not timed.

| Token | Configuration | Generation | Model proof and Lookup | BitZ evaluation proof and output | GKR | Verification | Peak physical memory |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1,024 | Before change | 32.30 seconds | 13.68 seconds | 14.14 seconds | 9.40 seconds | 2.82 seconds | 2.62 GiB |
| 1,024 | Sumcheck Integration, CPU | 30.62 seconds | 13.32 seconds | 12.88 seconds | 9.14 seconds | 2.79 seconds | 2.62 GiB |
| 1,024 | Sumcheck Integration, Metal | 29.61 seconds | 13.32 seconds | 11.90 seconds | 8.07 seconds | 2.81 seconds | 2.62 GiB |
| 2,048 | Before change | 41.08 seconds | 17.16 seconds | 18.21 seconds | 12.61 seconds | 3.27 seconds | 2.62 GiB |
| 2,048 | Sumcheck Integration, CPU | 39.87 seconds | 16.90 seconds | 17.31 seconds | 12.12 seconds | 3.25 seconds | 2.62 GiB |
| 2,048 | Sumcheck Integration, Metal | 37.94 seconds | 16.60 seconds | 15.81 seconds | 10.56 seconds | 3.23 seconds | 2.73 GiB |

All configurations could be verified from the file, and the Top-8 ID and logit matched for each input. The SHA-256 of the proof file also matched between the CPU and Metal after the integration. Metal's tally was 17 times with 1,024 tokens and 23 times with 2,048 tokens. GKR is an internal number of BitZ's evaluation proof, and since it overlaps between groups, the times are not added together. All 28 layers were not compared.

After standardizing the calculation after the second round of aggregation between CPU and Metal, we re-measured 1,024 tokens of Metal. Generation 29.53 seconds, GKR 7.85 seconds, validation 2.81 seconds, peak physical memory 2.62 GiB. After integration, the same proof file as the CPU was generated.

### Trial calculation to omit QK rounding remainder in blocks

Qwen3-0.6B real model weights, 14 bit fraction, input A and its reverse order. With forward pass, I got Q and K and the actual selected line shift. The lower limit where the probability of Softmax and the two types of table values used for row sum are all constant is 261,202. We surrounded the consecutive blocks at key 16, 32, and 64 positions by the average and maximum square distance of the integers, and counted whether the upper bound of the inner product for each query fell within this interval. Unfinished blocks on the boundary are not included. Proof generation - Verification has not been performed.

| Token/configuration | Causal cell | Saturated cell | Proofable cell with upper bound (width 16/32/64) |
|---|---:|---:|---:|
| 1,024, First 2 layers, Input A | 16,793,600 | 2,966,220 | 0 / 0 / 0 |
| 1,024, First 2 layers, reverse order | 16,793,600 | 3,007,334 | 0 / 0 / 0 |
| 2,048, First 2 layers, Connect input A twice | 67,141,632 | 14,772,728 | 0 / 0 / 0 |
| 2,048, First 2 layers, reverse order | 67,141,632 | 14,932,233 | 0 / 0 / 0 |
| 1,024, Total 28 layers, Input A | 235,110,400 | 16,479,886 | 0 / 0 / 0 |

With a total of 28 layers and 1,024 tokens, even if the remainder of all saturated cells can be removed, the reduction upper bound before padding is approximately 49.1 MiB. Since zero cells were actually omitted in the center and radius, we decided not to incorporate it into the proof.

### Lookup, projection, Causal Attention and GKR 3rd round

The comparison source is `dbad3769d`. Actual weight of Qwen3-0.6B, M3 Pro, 11 threads, Top-8 in the last 4 positions, 512 rows, FP119. 1,024 tokens are in the first 2 layers of input A, 2,048 tokens are in the first layer by connecting input A twice. Both include the final RMSNorm. In each trial, we created the same proof file as before the change, and the verification was successful.

| Input | Comparison | proof generation | Target section |
|---|---|---:|---:|
| 1,024 | Lookup only | 31.20 → 29.73 seconds | Lookup 3.72 → 3.52 seconds |
| 1,024 | Integer multiplication projection only | 31.20 → 30.08 seconds | reverse order and Lookup 13.43 → 13.30 seconds |
| 1,024 | Prototype to make the array outside the mask smaller | 31.20 → 31.04 seconds | reverse order and Lookup 13.43 → 13.88 seconds |
| 1,024 | Added GKR 3rd round Metal | 30.48 → 29.34 seconds | GKR 8.30 → 7.73 seconds |
| 2,048 | Added GKR 3rd round Metal | 38.65 → 38.29 seconds | GKR 10.90 → 10.23 seconds |
| 2,048 | Added version that skips calculations outside the causal mask | 37.73 → 36.85 seconds | reverse order and Lookup 16.53 → 15.95 seconds |

For the GKR comparison, only the third round was switched for the same prototype code. The prototype that only made the array smaller was slower in reverse order. In addition to arrays, the adopted version also omits Sumcheck calculations for pairs whose ends are outside the mask. Before the change of 2,048 tokens, the generation time was 38.53 seconds and the peak physical memory was 2.59 GiB, and the adopted version was 36.85 seconds and 2.67 GiB. Each row is counted once, and the time differences in the table are not added together. GKR 4th round remains as it is.

### Comparison after reducing the implementation to 6,500 lines

Reduced the Rust code for `src` from 7,037 lines to 6,500 lines, excluding tests. The included BitZ is 4,247 lines to 4,117 lines. Removed sparse columns for causal masks, partial histograms for Lookup, integration of BitZ packs and row dimension evaluation, and third round on Metal. Normalization and projection now use a common Sumcheck proof message. The streaming proof format has been updated to `ATLASMP3`, and reading from the previous proof file requires regeneration.

Qwen3-0.6B's first 1 layer + final RMSNorm, 2,048 tokens by connecting input A twice, Top-8 in the last 4 positions, 11 threads, BitZ Metal enabled. We compared the actual measurement of `d033c4718` before sorting and after sorting. Top-8's ID and logit match, and both were successfully verified from the file.

| Item | Before sorting | After sorting |
|---|---:|---:|
| proof generation | 36.85 seconds | 38.80 seconds |
| First commit | 1.31 seconds | 1.81 seconds |
| BitZ evaluation proof and export | 15.54 seconds | 16.46 seconds |
| Verification | 3.28 seconds | 3.02 seconds |
| Peak Physical Memory | 2.67 GiB | 2.73 GiB |

Once for each configuration. All 28 layers have not been measured. The proof file has changed from 197,737,672 bytes to 197,737,624 bytes.

### Per-core utilization of the 6,500-line version

`2256cb696`, Qwen3-0.6B real model weights first 2 layers + final RMSNorm, 1,024 tokens of input A, Top-8 in the last 4 positions. Measured once with M3 Pro, Rayon 11 thread, and BitZ Metal enabled. Generated in 32.06 seconds, verified from file in 2.70 seconds. Top-8's ID and logit matched the old trial at 29.34 seconds.

The CPU time counter for each core of macOS was sampled approximately every 500 ms, and weighted by the overlap of the measurement interval and process of each sample. Logical CPU numbers are checked in the device tree, P cores are 6 to 10, E cores are 0 to 5. Values for each core include other processes. The CPU time of the proof process was obtained separately and converted to machine time units. I did not measure the frequency because I used a counter that could be obtained without authorization.

| Process | Real time | P core average | E core average | CPU usage of proof process |
|---|---:|---:|---:|---:|
| proof generation | 32.06 seconds | 71% | 61% | 6.38 cores |
| forward pass | 3.53 seconds | 64% | 58% | 5.70 core minutes |
| First commit | 1.25 seconds | 72% | 53% | 6.12 core minutes |
| reverse order proof (excluding Lookup) | 9.30 seconds | 56% | 45% | 4.78 core minutes |
| Lookup | 3.77 seconds | 69% | 54% | 5.88 core minutes |
| BitZ second half | 13.25 seconds | 88% | 80% | 8.24 cores |
| Time period for waiting for results in the second half of BitZ | 8.97 seconds | 89% | 83% | 8.53 core minutes |

 For reverse order proof, the interval average for each P core is 52-63%, and for each E-core is 38-53%. Opening was being executed in parallel during the waiting period of the second half of BitZ, and the CPU usage of the process was higher than the entire second half. The waiting time is not added because it overlaps with the opening time. There is approximately 0.91 seconds from the end of the second half of BitZ to the end of generation, and this measurement does not subdivide it.

### Parallelization of attention head and tile evaluation

M3 Pro, Rayon 11 thread, BitZ Metal. The final RMSNorm was added to the first 2 layers (1,024 tokens) or the first 1 layer (2,048 tokens) of the Qwen3-0.6B real model weights, and the last 4 positions of Top-8 were included. For 2,048 tokens, input A was concatenated twice. Each configuration of the same input was measured once. Generation involves writing to a proof file. The standard is `3b7edc7b9`.

| Number of Tokens | Configuration | Generation | Attention | Softmax Sumcheck | QK reduction | Attention Process CPU Usage | Verification | Peak Physical Memory |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | Baseline | 30.84 seconds | 6.43 seconds | 2.28 seconds | 0.43 seconds | 4.95 core minutes | 2.68 seconds | 2.59 GiB |
| 1,024 | 2 heads shared | 29.73 seconds | 5.90 seconds | 2.07 seconds | 0.24 seconds | 5.03 core minutes | 2.67 seconds | 2.70 GiB |
| 1,024 | Tile evaluation parallel | 30.00 seconds | 6.07 seconds | 2.25 seconds | 0.43 seconds | 5.39 core minutes | 2.67 seconds | 2.67 GiB |
| 2,048 | Baseline | 40.92 seconds | 8.40 seconds | 4.30 seconds | 0.27 seconds | 5.60 core minutes | 3.15 seconds | 2.62 GiB |
| 2,048 | 2 heads shared | 38.42 seconds | 7.55 seconds | 3.90 seconds | 0.15 seconds | 5.99 core minutes | 3.06 seconds | 2.62 GiB |
| 2,048 | Tile evaluation parallel | 37.75 seconds | 7.03 seconds | 4.00 seconds | 0.27 seconds | 6.89 core minutes | 3.17 seconds | 2.73 GiB |

Average utilization (%) of each core's attention interval. The CPU number is the same as in the previous section. This includes the usage time of other processes.

| Number of tokens | Configuration | P6 | P7 | P8 | P9 | P10 | E0 | E1 | E2 | E3 | E4 | E5 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | Standard | 59 | 59 | 58 | 54 | 55 | 47 | 44 | 42 | 41 | 39 | 37 |
| 1,024 | 2 heads shared | 59 | 55 | 61 | 59 | 58 | 55 | 52 | 47 | 44 | 43 | 41 |
| 1,024 | Tile evaluation parallel | 61 | 61 | 64 | 60 | 60 | 53 | 49 | 46 | 45 | 43 | 41 |
| 2,048 | Standard | 61 | 66 | 70 | 59 | 67 | 82 | 81 | 62 | 58 | 56 | 55 |
| 2,048 | 2 heads shared | 67 | 63 | 62 | 63 | 62 | 56 | 57 | 53 | 52 | 51 | 50 |
| 2,048 | Tile evaluation parallel | 73 | 70 | 75 | 69 | 75 | 67 | 65 | 62 | 60 | 59 | 58 |

The two-head version shares the Sumcheck challenge with two Q-heads referencing the same KV head, cutting the QK reduction time by about half. The implementation excluding tests increased by 145 lines to 6,645 lines. In the adopted tile version, each tile is evaluated independently at the evaluation point of Softmax Sumcheck, and the results are written in the same order as before in the proof. At 2,048 tokens, Attention was reduced by 16% and the CPU usage of the proof process increased by about 1.3 cores. Peak physical memory increased by 0.12 GiB. The generation time also includes the time fluctuations of Lookup and BitZ.

The proof was verified in all trials, and the ID and logit of Top-8 matched the standard. The proof of the tile version is the same as the standard, 145,261,936 bytes and 197,737,624 bytes. The 256 tokens, first 2 layers, and Top-8 proofs that were additionally compared with the adopted version and the standard also matched SHA-256. Generation time for all 28 layers has not been measured.

#### Area with low core utilization

CPU samples of the parallel version of the same tile at approximately 500 ms intervals were reviewed in chronological order with the forward pass start at 0 seconds. For 2,048 tokens, the end of the first commit is 5.33 seconds and the start of reverse order attention is 8.32 seconds. In the intervening periods of 5.46 to 5.96 seconds and 6.47 to 6.97 seconds, the proof process used only about 1.02 cores and 0.97 cores, respectively. Even with 1,024 tokens, it dropped to about 1.00 cores at 4.14 to 4.65 seconds immediately after the first commit and before reverse order attention.

For 2,048 tokens, it decreased to about 2.61 cores in 16.58 to 17.08 seconds during Lookup, and about 1.72 cores in 35.75 to 36.26 seconds in the second half of BitZ. There was a section for about one core for preparation before measurement and for verification after generation. The valley of about 1 core during generation is also in the section immediately after the first commit. From the 500 ms average and the current timing, it is not possible to distinguish whether that interval is serial calculation, waiting for I/O or synchronization, or whether both occurred within the window. If you want to check, add Top-K before reverse order attention, final Norm, layer trace reading, MLP boundary, and overlap with the CPU time of proof process.

#### Top-8 weight calculation and final layer trace

Qwen3-0.6B's first 2 layers, 1,024 tokens and first 1 layer, 2,048 tokens. M3 Pro, 11 threads, BitZ Metal, Top-8 in last 4 positions. With the same input, we measured the standard, the parallel version of row weighted aggregation, and the version that left the final layer in memory in addition to parallelization, each once. The CPU time was sampled approximately every 50 ms, and the overlap between the target section and the window that took less than 2 cores was counted.

| Number of tokens | Configuration | Top-8 reverse order | Same CPU usage | layer Total trace restoration | From after commit to first attention | Less than 2 cores in the same interval | proof generation |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1,024 | Baseline | 0.62 seconds | 1.21 core minutes | 0.62 seconds | 1.75 seconds | 1.09 seconds | 29.81 seconds |
| 1,024 | Parallel row aggregation | 0.12 seconds | 8.48 cores | 0.62 seconds | 1.17 seconds | 0.43 seconds | 29.54 seconds |
| 1,024 | Parallelization + final layer retained | 0.11 seconds | 9.44 cores | 0.31 seconds | 0.84 seconds | 0.11 seconds | 29.02 seconds |
| 2,048 | Baseline | 0.64 seconds | 1.10 core minutes | 0.88 seconds | 2.95 seconds | 1.89 seconds | 39.50 seconds |
| 2,048 | Parallel row aggregation | 0.12 seconds | 9.22 cores | 0.91 seconds | 2.42 seconds | 1.09 seconds | 37.21 seconds |
| 2,048 | Parallelization + final layer retained | 0.12 seconds | 9.08 cores | 0.00 seconds | 1.48 seconds | 0.24 seconds | 35.15 seconds |

The low operating time of the adopted version is the total from the start of forward pass to the end of BitZ, 1,024 tokens from 3.21 seconds to 1.52 seconds, and 2,048 tokens from 5.20 seconds to 2.02 seconds. In the version with 2,048 tokens, 0.76 seconds remain in the BitZ section. The top-8 vocabulary row aggregation is parallelized using a shared row aggregation function, so the same changes are applied to other projections. The restoration of the final layer is omitted, and the previous layers use files as usual. Peak physical memory is 2.63 GiB to 2.62 GiB for 1,024 tokens and 2.64 GiB to 2.62 GiB for 2,048 tokens. The proof was verified in all trials, and the Top-8 and SHA-256 of the proof file matched for each input. All 28 layers have not been measured.

#### Distribution of low-utilization intervals

The 34.68 seconds from the start of forward pass to the end of BitZ, including 2,048 tokens, top 1 layer, and Top-8 of the adopted version, were classified by process CPU usage. 2.02 seconds for less than 2 cores, 11.19 seconds for 2 or more but less than 8 cores, and 21.47 seconds for 8 cores or more. Out of Attention's 6.74 seconds, 2 or more but less than 8 cores was 3.00 seconds, and Lookup's 5.08 seconds was 2.35 seconds. The simple deficit when comparing CPU usage with 11 cores is about 20 core seconds in a window with less than 2 cores, and about 63 core seconds in a window with 2 or more but less than 8 cores. This difference is not an estimate of the time that can be recovered by parallelization.

The time is the number of seconds from the start of forward pass. The longest continuous window of less than 2 cores was 33.29 to 33.62 seconds at the end of BitZ. The trough between 18.33 and 18.49 seconds is also within BitZ. Lookup finished at 18.26 seconds and BitZ started at 18.28 seconds. This timing does not distinguish whether repack, GKR, synchronization, or output caused each valley in BitZ.

#### Attention and Lookup branching, layer trace lookahead

Actual weight of Qwen3-0.6B, first 2 layers, 1,024 tokens or first 1 layer, 2,048 tokens. M3 Pro, Rayon 11 thread, BitZ Metal, Top-8 in last 4 positions. Once for each configuration. The standard is `153ec9019`. CPU usage was acquired at approximately 50 ms intervals, and the average value and low operating time were calculated from the start of forward pass to the end of BitZ. The criteria for low utilization is less than 2 cores of proof process usage.

| Number of tokens | Configuration | proof generation | Attention | Lookup | BitZ | Average CPU usage | Low utilization | Peak physical memory |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | Baseline | 28.92 seconds | 5.65 seconds | 3.71 seconds | 12.66 seconds | 7.14 core minutes | 1.59 seconds | 2.735 GiB |
| 1,024 | Read ahead + BitZ delivery order | 29.02 seconds | 5.63 seconds | 3.79 seconds | 12.94 seconds | 7.22 core minutes | 1.12 seconds | 2.586 GiB |
| 1,024 | Parallelization of read ahead, BitZ delivery order, and Lookup | 28.21 seconds | 5.99 seconds | 3.09 seconds | 12.70 seconds | 7.35 cores | 1.37 seconds | 2.617 GiB |
| 1,024 | Parallelization of read ahead, BitZ delivery order, and Attention | 27.83 seconds | 4.41 seconds | 3.80 seconds | 13.32 seconds | 7.43 cores | 1.37 seconds | 2.586 GiB |
| 1,024 | Combination of 4 plans | 26.37 seconds | 4.49 seconds | 2.90 seconds | 12.67 seconds | 7.85 core minutes | 0.82 seconds | 2.617 GiB |
| 1,024 | Adopted version (Attention/Lookup/Lookahead) | 25.99 seconds | 4.39 seconds | 3.01 seconds | 12.05 seconds | 7.98 core minutes | 0.81 seconds | 2.586 GiB |
| 2,048 | Baseline | 36.45 seconds | 6.88 seconds | 5.25 seconds | 17.00 seconds | 7.67 core minutes | 2.02 seconds | 2.586 GiB |
| 2,048 | Read ahead + BitZ delivery order | 35.92 seconds | 6.97 seconds | 5.02 seconds | 16.79 seconds | 7.73 core minutes | 1.97 seconds | 2.672 GiB |
| 2,048 | Combination of 4 plans | 33.92 seconds | 5.51 seconds | 4.24 seconds | 17.18 seconds | 8.14 core minutes | 1.42 seconds | 2.617 GiB |
| 2,048 | Adopted version (Attention/Lookup/Lookahead) | 34.09 seconds | 5.82 seconds | 4.08 seconds | 17.12 seconds | 8.12 core minutes | 1.44 seconds | 2.586 GiB |

Attention moves up to 2 query heads in the same KV group, and Lookup moves up to 2 batches of Sumcheck after the common table evaluation point and partial sum are determined into concurrent mode. The branch position and number are reflected in the transcript, and the final digest and evaluation request are merged in a fixed order. The proof format is `ATLASMP4`. Read-ahead only targets the next layer of traces to be proofed. In a two-layer comparison of 1,024 tokens, the layer restoration measured by a normal reverse order loop went from 0.31 seconds to almost zero. The memory load of read ahead has not been evaluated for all 28 layers.

The BitZ delivery order is a prototype in which the next group is passed before writing the previous result. For 2,048 tokens where no read-ahead occurs, the BitZ interval for less than two cores was 0.77 seconds to 0.81 seconds, and no reduction was observed. The adopted version uses the conventional delivery order. Verified from the file in all trials, and the Top-8 of each input matched. Trials using only look-ahead and BitZ delivery order also matched the standard and proof SHA-256. The time for all 28 layers has not been measured.

####  CPU usage and actual time after parallelization

The 2,048 tokens before and after the change were re-aggregated from the same approximately 50 ms sample. CPU time is the sum of proof processes. P/E is the average utilization of each core, including other processes.

| Process | Actual time | CPU time | P core average | E core average |
|---|---:|---:|---:|---:|
| Attention | 6.88 → 5.82 seconds | 47.47 → 46.84 core seconds | 74 → 85% | 65 → 77% |
| Lookup | 5.25 → 4.08 seconds | 36.57 → 34.47 core seconds | 78 → 86% | 65 → 73% |
| BitZ | 17.00 → 17.12 seconds | 142.28 → 143.19 core seconds | 86 → 87% | 79 → 81% |

The total reduction in attention and lookup is 2.22 seconds, which accounts for most of the 2.36 seconds reduction in overall proof generation. In BitZ, the time for less than 2 cores decreased from 0.77 seconds to 0.49 seconds, while the time for 2 or more but less than 8 cores increased from 4.00 seconds to 4.28 seconds, and the overall time remained unchanged. In the adopted version, BitZ takes about half the proof generation time.

Looking at the continuous low-performance period of the adopted version in terms of time since the start of forward pass, the longest of 2,048 tokens is 3.32 to 3.53 seconds during the first commit and 5.16 to 5.38 seconds during MLP reverse order. BitZ also has valleys of 16.53 to 16.70 seconds and 32.31 to 32.47 seconds. Because each configuration was performed once, in-process causes and reproducibility cannot be distinguished from this recount.

#### BitZ partitioning and Attention/Lookup scheduling

Qwen3-0.6B real model weights, 1,024 tokens in the first 2 layers, 2,048 tokens in the first layer. Including the last 4 positions of Top-8, M3 Pro, Rayon 11 thread, BitZ Metal. Once for each configuration. The standard is `bd9ca13fd`. The average CPU usage and time for less than 2 cores were aggregated from approximately 50 ms samples from the start of forward pass to the end of BitZ.

| Number of tokens | Configuration | Generation | First commit | Attention | Lookup | Late BitZ | Average CPU | Less than 2 cores | Peak physical memory |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | Baseline | 27.33 seconds | 1.28 seconds | 4.55 seconds | 3.02 seconds | 13.04 seconds | 7.62 core minutes | 0.94 seconds | 2.586 GiB |
| 1,024 | Split within BitZ | 26.29 seconds | 1.25 seconds | 4.51 seconds | 2.92 seconds | 12.03 seconds | 7.96 core minutes | 0.56 seconds | 2.618 GiB |
| 1,024 | Division within BitZ + Attention/Lookup maximum of 4 items | 26.18 seconds | 0.88 seconds | 3.59 seconds | 2.65 seconds | 13.80 seconds | 7.87 core minutes | 1.74 seconds | 2.641 GiB |
| 1,024 | Maximum of 2 Lookups in the same prototype | 26.31 seconds | 0.89 seconds | 3.68 seconds | 2.82 seconds | 13.37 seconds | 7.80 core minutes | 1.87 seconds | 2.680 GiB |
| 2,048 | Baseline | 34.86 seconds | 1.55 seconds | 5.71 seconds | 4.43 seconds | 17.28 seconds | 8.02 core minutes | 1.21 seconds | 2.586 GiB |
| 2,048 | Split within BitZ | 34.03 seconds | 1.24 seconds | 5.87 seconds | 4.23 seconds | 17.01 seconds | 8.24 core minutes | 0.82 seconds | 2.617 GiB |
| 2,048 | Division within BitZ + Attention/Lookup maximum of 4 items | 33.61 seconds | 1.09 seconds | 5.86 seconds | 5.34 seconds | 15.55 seconds | 8.23 cores | 0.86 seconds | 2.703 GiB |
| 2,048 | Maximum of 2 Lookups in the same prototype | 36.56 seconds | 1.34 seconds | 5.67 seconds | 4.31 seconds | 19.16 seconds | 7.64 cores | 0.54 seconds | 2.617 GiB |

Applying only the split within BitZ with 2,048 tokens, the total initial pack went from 1.121 seconds to 0.749 seconds, the repack went from 1.570 seconds to 1.063 seconds, and the row dimension evaluation calculation went from 1.041 seconds to 0.937 seconds. With the first pack, the proof process went from using an average of 5.90 to 9.24 cores of CPU. In the second half of BitZ, the time that was less than 2 cores decreased from 0.60 seconds to 0.28 seconds. Preparations for other groups may overlap during GKR tracing time. The standard time for less than 2 cores in that section was 0.055 seconds, and no changes were added to overlap GKR groups. When only BitZ was changed, the SHA-256 of the proof file matched the standard.

What we adopted was internal division of BitZ. Changing the input order of Attention and Lookup shortened Attention and Lookup by 1,024 tokens. With 2,048 tokens, the speedup in the target section is not stable, so the current fixed pair will be used. In both trials where only the row count of the prototype was changed, the proof SHA-256 of the same input matched. The proof was verified in all trials, and the Top-8 results for the same input matched. All 28 layers have not been measured.

The longest continuous interval of less than 2 cores in the adopted version is 1.344 to 1.452 seconds (0.108 seconds) during forward pass for 1,024 tokens, and 4.954 to 5.120 seconds (0.165 seconds) during MLP reverse order for 2,048 tokens. For 2,048 tokens, there is also a valley of 0.110 seconds between 32.239 and 32.349 seconds in the second half of BitZ. The time is the forward pass start standard. The time for 2 or more and less than 8 cores is 10.01 seconds and 10.37 seconds, respectively.

#### BitZ advance preparation and Sumcheck column parallelization

Actual weight of Qwen3-0.6B, M3 Pro, Rayon 11 thread, BitZ Metal, Top-8 in the last 4 positions. 1,024 tokens are in the first 2 layers, 2,048 tokens are in the first layer. The standard is `4974cc021`. Once for each configuration. The low operating time was calculated at approximately 50 ms intervals from the start of forward pass to the end of BitZ.

| Number of tokens | Configuration | Generation | Attention | Lookup | Second half of BitZ | Average CPU | Less than 2 cores | 2 or more and less than 8 cores | Peak physical memory |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | Baseline | 25.55 seconds | 4.52 seconds | 2.90 seconds | 12.21 seconds | 8.08 core minutes | 0.39 seconds | 9.01 seconds | 2.617 GiB |
| 1,024 | Sumcheck column parallelization | 24.90 seconds | 4.26 seconds | 2.81 seconds | 11.98 seconds | 8.21 cores | 0.46 seconds | 7.95 seconds | 2.672 GiB |
| 1,024 | BitZ advance preparation | 25.24 seconds | 4.33 seconds | 2.96 seconds | 11.84 seconds | 8.21 core minutes | 0.40 seconds | 7.79 seconds | 2.617 GiB |
| 2,048 | Baseline | 34.17 seconds | 5.90 seconds | 4.29 seconds | 16.98 seconds | 8.12 core minutes | 1.16 seconds | 10.64 seconds | 2.735 GiB |
| 2,048 | Sumcheck column parallelization | 32.43 seconds | 5.82 seconds | 3.97 seconds | 16.15 seconds | 8.53 core minutes | 0.85 seconds | 9.04 seconds | 2.617 GiB |
| 2,048 | BitZ advance preparation | 32.25 seconds | 5.46 seconds | 4.17 seconds | 16.17 seconds | 8.57 core minutes | 0.88 seconds | 8.85 seconds | 2.617 GiB |

BitZ's advance preparation with 1,024 tokens is 0.083 seconds, and the wait after Lookup is 0.02 ms. BitZ's advance preparation with 2,048 tokens is 0.068 seconds, and the wait after Lookup is 0.02 ms. The SHA-256 of the Top-8 and proof files matched the standard in all trials, and the proof was also verified. All 28 layers have not been measured.

The column parallelization adopted is that even if one column is short, if the work of the whole column is sufficient, it can be folded into parallel between columns. Also uses parallel partitioning within long sequences. The total reduction in Attention and Lookup is 0.35 seconds for 1,024 tokens and 0.40 seconds for 2,048 tokens. The overall difference in proof generation also includes fluctuations in BitZ, etc., which are not subject to change. Advance preparation alone was not used because the potential for reduction was less than 0.1 seconds for both inputs.

####  Parallelization of Sumcheck chain and Lookup/BitZ between layers

Total 28 layers of Qwen3-0.6B, 1,024 tokens of input A, Top-8 in the last 4 positions. For the 127,298 BitZ columns registered with forward pass, we obtained the registration source layer, actual bit width, shape, and whether or not they were derived from Lookup. File output of witness and layer traces and proof generation have been omitted. Assuming that the normal evaluation requests for a layer are completed by the reverse order proof of that layer, and the evaluation requests for Lookup are completed when the Lookup for the target layer section is completed, we estimated the time when each group is completed. The start time of shared columns needs to be adjusted depending on the actual dependencies.

| Configuration | Can start at the end of 14 layers | Percentage of input after padding | All groups | Input after padding |
|---|---:|---:|---:|---:|
| Current layout/all layer Lookup | 1 group | 0.4% | 235 groups | 7,492 MiB |
| Current layout/Lookup in 2 layers | 31 groups | 13.2% | 235 groups | 7,492 MiB |
| BitZ is also divided at the boundary of 1 layer | 127 groups | 50.8% | 251 groups | 7,640 MiB |
| BitZ is also divided at the boundary of 2 layers | 122 groups | 50.7% | 240 groups | 7,592 MiB |
| BitZ is also divided at the boundary of 4 layers | 104 groups | 44.0% | 238 groups | 7,530 MiB |
| BitZ is also divided at the boundary of 8 layers | 70 groups | 29.6% | 237 groups | 7,520 MiB |

Reproducing the current bucketing results in 235 groups and 7,492 MiB, which is consistent with past all-layer measurements. When BitZ is also divided at the boundary of 2 layers, there are 240 groups and an input of 7,592 MiB. +100 MiB is the total amount of data passed to BitZ after padding, and the increase in peak RAM and proof size is not measured. In implementation, BitZ is started after all Lookups are completed in the current path. The table is a placement simulation based on the separation of transcripts and finalization of evaluation requests, and is not the result of actually starting BitZ midway.

In the first 4 layers, a transcript was actually provided for each Lookup in 2 layers, and the previous Lookup was superimposed on the remaining chain. BitZ placement and evaluation proof starting position are the same as the standard. Each configuration once, 11 threads, BitZ Metal, Top-8 included. Generation includes file output. The average CPU and low operating time were calculated at approximately 50 ms intervals from the start of forward pass to the end of BitZ.

| Configuration | proof generation | reverse order phase | Total lookup interval | Average CPU | Less than 2 cores | 2 or more and less than 8 cores | Peak physical memory | proof size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Total layer Lookup | 53.39 seconds | 17.54 seconds | 5.56 seconds | 7.79 core minutes | 3.37 seconds | 17.71 seconds | 2.57 GiB | 277.24 MiB |
| 2 layers in series | 51.02 seconds | 17.48 seconds | 5.72 seconds | 8.07 cores | 1.47 seconds | 17.07 seconds | 2.70 GiB | 277.25 MiB |
| 2 layers/chain | 48.42 seconds | 16.01 seconds | 6.65 seconds | 8.41 cores | 0.97 seconds | 14.45 seconds | 2.62 GiB | 277.25 MiB |

The parallel version of Lookup overlaps with Attention and MLP's reverse order proof by 3.78 seconds, and the wait at the boundary with the next interval is 0.000 seconds. Verification from files and Top-8 matching were confirmed for all configurations. The SHA-256 of the serial version and parallel version proof files of 2 layers each matched. This comparison does not include changes that brought BitZ forward and does not include prototype code.

#### Actual measurement of moving Lookup and BitZ forward in the first 8 layers

Real weight of Qwen3-0.6B, 1,024 tokens of input A, first 8 layers and final RMSNorm, Top-8 in the last 4 positions. M3 Pro, Rayon 11 thread, BitZ Metal. Once for each configuration. The standard is `876377112`. In the prototype, Lookup and BitZ groups are separated by a 2 layers or 4 layers boundary. The Sumcheck chain between layers is continuous, and Lookup for the section where evaluation requests are complete, Sumcheck for row dimension, and evaluation proof for BitZ are started from the same worker thread. Place up to one unstarted section in the queue. The final Norm and Top-8 columns were included in the last section. The worker returns the BitZ proofs within the interval all at once, so the granularity of writing is different from the current method. The first commitment was finalized for all sections before the chain.

| Configuration | proof generation | chain | BitZ completed when chain ends | BitZ calculation ends from chain end | Average CPU | Peak physical memory | proof capacity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current | 112.52 seconds | 23.94 seconds | 0/67 group (0.0%) | 68.77 seconds | 7.35 cores | 2.62 GiB | 554.80 MiB |
| 2 layers | 104.83 seconds | 42.19 seconds | 23/68 groups (33.8%) | 43.73 seconds | 7.92 cores | 2.73 GiB | 562.18 MiB |
| 4 layers | 99.77 seconds | 33.18 seconds | 9/68 groups (13.2%) | 47.97 seconds | 8.26 cores | 2.63 GiB | 554.75 MiB |

For every 2 layers, BitZ and chain overlapped for 27.59 seconds. The time it took to queue the next section before the chain ended was 3.36 seconds. The waiting time to input the entire section is 12.40 seconds. For every 4 layers, BitZ and chain overlapped for 12.84 seconds. The time it took to queue the next section before the chain ended was 0.00 seconds. The waiting time to input all sections is 0.00 seconds. CPU usage is sampled at approximately 50 ms intervals from the start of forward pass to the end of the last BitZ calculation. Proof generation also includes final writing to a file. Verification from the file was successful for all configurations, and the Top-8 ID and logit matched. All 28 layers have not been measured. The prototype was limited to a comparative build.

 The process CPU time from the start of forward pass to the end of the final BitZ calculation is currently 809.6 core seconds, 810.4 core seconds for the 2 layers version, and 805.4 core seconds for the 4 layers version. The proof generation of the 4 layers version was reduced by about 11%, but the CPU time in the measurement range was reduced by about 0.5%. The 2 layers version completed 14 more groups of BitZ by the end of the chain than the 4 layers version, but the chain was 9.01 seconds longer and the proof generation was also 5.06 seconds longer. The chain difference that can be explained only by waiting for group input is about 3.36 seconds, and the rest is not separated from this measurement.

#### Exporting BitZ by group and degree of parallelism in chain

Real weight of Qwen3-0.6B, 1,024 tokens of input A, Top-8 in last 4 positions. The first 8 layers and all 28 layers were measured once for each configuration using M3 Pro, Rayon 11 thread, and BitZ Metal. Using the previous prototype of starting Lookup and BitZ for each 4 layers, I exported the completed BitZ proof to a file one group at a time. In the trial with the 3-thread limit, BitZ re-preparation, row dimension Sumcheck, and evaluation proof, which start while the chain overlaps, were placed in a dedicated Rayon pool. Chain and Lookup used the existing shared pool. The average CPU was calculated at approximately 50 ms intervals from the start of forward pass to the end of BitZ.

| Configuration | proof generation | chain | BitZ completed at chain end | BitZ end from chain end | Average CPU | Peak physical memory | proof capacity | verification |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Export in sections of 8 layers and 4 layers (previous) | 99.77 seconds | 33.18 seconds | 9/68 group | 47.97 seconds | 8.26 cores | 2.63 GiB | 554.75 MiB | 7.98 seconds |
| 8 layers, Export in groups | 100.43 seconds | 31.12 seconds | 7/68 groups | 50.06 seconds | 8.19 cores | 2.66 GiB | 554.75 MiB | 7.75 seconds |
| 8 layers - Export in groups - Limit BitZ to 3 threads during chain | 102.42 seconds | 29.95 seconds | 4/68 groups | 53.41 seconds | 7.99 cores | 2.59 GiB | 554.75 MiB | 7.95 seconds |
| 28 layers, Export in groups | 370.27 seconds | 207.24 seconds | 144/238 groups | 82.40 seconds | 7.92 cores | 4.16 GiB | 1,970.14 MiB | 27.66 seconds |

For layer 8, a total of 0.20 seconds was used to export each group. The difference from the trial written in sections of 4 layers is +0.66 seconds. When limiting to 3 threads, the chain was shortened by 1.17 seconds, but the time from the end of the chain to the end of the last BitZ increased by 3.35 seconds, making the whole chain longer by 1.99 seconds. In the two trials for each group of 8 layers, Top-8 and SHA-256 of the proof file matched. The SHA-256 of the proof file is `7c443bba966d6b5a7d1f8ec10ccb7b5a1380446e332a10a5b2703d7a401d8e08`.

For all 28 layers, the previous all-layer measurement `cb14913b7` was 490.49 seconds. All layers were not compared on the same day. In this trial, BitZ's calculation overlapped with chain by 155.71 seconds, and the total time for writing out each group was 2.76 seconds. A total of 85.24 seconds were spent waiting to queue the next section, of which 64.18 seconds were spent before the chain ended. Verification from the file was successful. The past measurements of all 28 layers and the Top-8 ID and logit output matched. This time, the SHA-256 excluding the trailing newline of the `TOP ` line is `50eede4e1e916fe95b043dd0aa44cdba2e696a31e886e00b5ec68057323feff8`. The prototype was run using the measurement build. For all layers, the forward pass took 53.45 seconds, the first commit took 15.97 seconds, the total Lookup took 48.81 seconds, and the BitZ section of the write took 227.05 seconds. Lookup, BitZ, and chain overlap, so each interval cannot be simply added. CPU usage was less than 2 cores for 24.39 seconds out of 359.17 seconds from the start of forward pass to the end of BitZ. Since BitZ operates even while waiting for section input, reducing waiting time does not directly reduce generation time.

#### BitZ evaluation proof is processed in parallel by two groups

1,024 tokens, first 8 layers, and last 4 positions of Top-8 were remeasured using the same configuration as the 112.52 second version without dividing into 4 layers. M3 Pro, Rayon 11 thread, BitZ Metal. Using the real model weightss of Qwen3-0.6B and input A, use the same binary and change only the number of workers for evaluation proof, once for each configuration. The preparation up to the row dimension Sumcheck was processed in the existing order, and the completed evaluation proof was also written out in the original group order.

| Number of workers | proof generation | Overall BitZ | Average CPU during BitZ | Less than 2 cores in 10 seconds before BitZ ends | Peak physical memory | Verification |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 108.70 seconds | 54.97 seconds | 8.02 core minutes | 5.58 seconds | 2.63 GiB | 7.84 seconds |
| 2 | 101.77 seconds | 49.44 seconds | 8.75 core minutes | 5.21 seconds | 2.64 GiB | 7.78 seconds |

The overall speed was reduced by 6.93 seconds (6.4%), and the BitZ section was reduced by 5.53 seconds. The two evaluation proofs overlapped by 40.69 seconds. Among the low operating times at the end, the time when no evaluation proof worked and the next group was being prepared was 5.55 seconds for 1 worker and 5.19 seconds for 2 workers. The preparation is an interval that combines BitZ recommitment, row dimension Sumcheck, and subsequent evaluation data creation, and the details are not separated in this measurement. This is a different prototype from the 99.77 seconds for the first 8 layers of the 4-layer version and 370.27 seconds for all 28 layers, and all 28 layers of the 2-worker version have not been measured.

File verification of both configurations was successful, and the SHA-256 of the Top-8 and proof files matched. proof is 581,750,267 bytes, SHA-256 is `8a340ef9373267fedf16795dd579e2e8d8b435b70587655f4b244d21e1758a19`.

The prototype, which took 370.27 seconds for a total of 28 layers, was saved in `b5e5e6af1` of `codex/bitz-four-layer-pipeline` along with the measurement test. Use `bitz_stream_probe` and do not set `ATLAS_BITZ_OVERLAP_THREADS` in `ATLAS_WINDOW=4`. For this comparison, specify `ATLAS_BITZ_OPEN_WORKERS=1` or `2` with `bitz_parallel_groups_probe` of `codex/bitz-parallel-openings`. For both tests, enable `safetensors-weights,bitz-metal` and specify `ATLAS_TOKENS=1024`, `ATLAS_BITZ_METAL=1`, and `RAYON_NUM_THREADS=11`. `ATLAS_MODEL` is the directory containing the weights and settings, and `ATLAS_TOKEN_FILE` is the space-separated token ID file. For the first 8 layers, share the weight of Qwen3-0.6B and set the setting `num_hidden_layers` to 8.

#### Adopting the four-layer configuration and starting Lookup early

Qwen3-0.6B real model weights, 1,024 tokens in input A, Top-8 in last 4 positions, M3 Pro, Rayon 11 threads. We measured separately the thread that prepares Lookup for the next section and the thread that advances BitZ of the currently executed section. There is only one Lookup section that can lead while BitZ is moving. Each configuration was compared once. The previous measurement was used for the 370.27 seconds of all 28 layers that had been saved.

| Configuration | proof generation | Verification from file | Peak physical memory | proof size |
|---|---:|---:|---:|---:|
| First 8 layers, re-measurement of saved 4 layers version, with Metal | 112.41 seconds | 7.95 seconds | 2.94 GiB | 581,693,468 bytes |
| First 8 layers / adopted 4 layers version / with Metal | 116.99 seconds | 8.11 seconds | 2.76 GiB | 581,693,468 bytes |
| First 8 layers, Lookup precedence, with Metal | 103.11 seconds | 7.78 seconds | 2.63 GiB | 581,693,468 bytes |
| First 8 layers, Lookup precedence, no Metal | 107.71 seconds | 7.81 seconds | 2.62 GiB | 581,693,468 bytes |
| Total 28 layers / Saved 4 layers version / Metal included | 370.27 seconds | 27.66 seconds | 4.16 GiB | 2,065,843,673 bytes |
| Total 28 layers, Lookup precedence, Metal included | 382.23 seconds | 28.12 seconds | 4.37 GiB | 2,065,843,673 bytes |

In the Lookup advance version with all 28 layers, the time of Lookup and BitZ overlapped by 56.24 seconds, and the time from the start of the forward pass to the end of the chain went from 276.76 seconds to 259.15 seconds. The waiting time for section entry before the end of the chain was reduced from 64.18 seconds to 35.06 seconds. On the other hand, the total Lookup section increased from 48.81 seconds to 63.34 seconds, and the total BitZ section increased from 227.05 seconds to 284.66 seconds. Overall proof generation is +11.97 seconds. The average CPU usage of the process until BitZ ends is 7.92 to 7.43 cores. The pre-Lookup code and measurement tests were saved in `codex/bitz-staged-lookup` (`fa156cf36`).

The adopted 4-layer version performs Lookup for a certain section, then BitZ for the same section, and advances the reverse order chain in the meantime. BitZ's proof is written out for each group. The file format is `ATLASBW1`. For the first 8 layers of proof files compared, SHA-256 and Top-8 matched in the saved version, with or without Metal preceding Lookup, and in the adopted code. Verification from the file was successful in both configurations for a total of 28 layers, and the Top-8 ID and logit matched.

The presence or absence of Metal was compared using the same binary and input in the first 8 layers of Lookup. With Metal, the time was reduced by 4.60 seconds. Metal processes the aggregation of BitZ's GKR leaves, and the Lookup and Sumcheck on the model side are performed by the CPU. The first 8 layers of the saved version were previously 100.43 seconds, but this time the remeasurement was 112.41 seconds. The adopted code this time was 116.99 seconds, which was 4.58 seconds longer than the saved version immediately after. Each comparison was made once, and the cause of the difference was not determined. All 28 layers without Metal and all layers of the adopted code are not measured.

#### Re-measurement after stopping Spotlight indexing

Stopped Spotlight indexing of data volumes after reboot. I reran the binaries used in the previous comparison on the same M3 Pro and Rayon 11 thread. The normal route is equivalent to `ac2185081`, the saved version is equivalent to `b5e5e6af1`, and the Lookup advance version is equivalent to `fa156cf36`. The weight of Qwen3-0.6B is the same as last time `c1899de289a04d12100db370d81485cdf75e47ca`. Restored input A and found that the SHA-256 of the space-separated input token ID matched `13588a54268bb503143af05e80c7d8feb2c7a8abb5d93a37ccc1c176a524e67a`. 1,024 tokens, including the last 4 positions of Top-8. Each configuration once in the order listed in the table. The CPU load other than Atlas is estimated from the difference between the Mac's overall utilization from the start of forward pass to the end of the final BitZ and the Atlas process CPU time.

| Configuration | proof generation | Verification from file | Peak physical memory | Average non-Atlas CPU |
|---|---:|---:|---:|---:|
| 8 layers / saved 4 layers version / with Metal | 102.19 seconds | 7.70 seconds | 2.63 GiB | 0.54 core minutes |
| 8 layers, Normal route, With Metal | 102.42 seconds | 7.78 seconds | 2.59 GiB | 1.01 cores |
| 8 layers, Lookup precedence, Metal included | 102.53 seconds | 8.14 seconds | 2.68 GiB | 1.09 core minutes |
| 8 layers, Lookup precedence, No Metal | 106.21 seconds | 7.65 seconds | 2.75 GiB | 1.06 core minutes |
| 28 layers, Normal route, With Metal | 366.14 seconds | 27.61 seconds | 4.22 GiB | 0.88 core minutes |
| 28 layers, Lookup precedence, Metal included | 348.30 seconds | 26.70 seconds | 4.43 GiB | 0.56 core minutes |

In the previous re-measurement of 8 layers, both the adopted code and the saved version used an average of about 3 cores other than Atlas. After re-measuring, the difference in generation time between the saved version and the adopted code was +0.23 seconds. The difference between the previous version of Lookup with and without Metal is 3.68 seconds (3.5%) shorter with Metal. For layer 8, SHA-256 and Top-8 of the proof matched, including past files.

For a total of 28 layers, the difference between the generation time of the Lookup advance version and the normal route is -17.84 seconds. forward pass From the start to the end of the chain is 275.74 seconds and 238.67 seconds, and from the end of the chain to the end of the last BitZ is 82.49 seconds and 100.51 seconds. The overlap between Lookup and BitZ is 0.00 seconds and 48.98 seconds. The total of BitZ interval is 229.57 seconds and 259.29 seconds. Both proofs are 2,065,843,673 bytes, and SHA-256 `4f64205a20ce83ded0425844df291d01f9123ac9b15ab1d053193644ee99a060` and Top-8 match. All layers without Metal were not measured.

#### Batching Attention heads and integer projections during tracing

Attention calculates QK score, Softmax and P×V for up to 2 heads in parallel. The values for proof are recorded in the conventional head order. If the score for one head and the main Softmax array exceeds 32 MiB, calculate for each head. Write the QK score and remainder directly to their respective arrays. Linear projection calculates the sum of products using the same weights for the two tokens. Use this when you know that both sums of products fit into signed 64 bits, and handle fractional or wide sums of products using the traditional dot product.

Qwen3-0.6B, 28 layers total, 1,024 tokens on input A, M3 Pro, Rayon 11 threads, no Spotlight indexing of data volumes. I compared only Trace once for each configuration, and stopped when I finished recording the values for forward pass and proof. Before the change, I used the same code as the normal route of `c3c096d6d`.

| Configuration | Trace | Average CPU for Atlas | Less than 2 cores | Average CPU for non-Atlas |
|---|---:|---:|---:|---:|
| Before change | 48.78 seconds | 5.91 core minutes | 8.63 seconds | 0.71 core minutes |
| After change | 38.06 seconds | 7.10 cores | 5.18 seconds | 0.52 cores |

Trace was reduced by 10.73 seconds (22.0%). This measurement does not separate the effects of head parallelization and projection changes.

The entire proof including Top-8 in the last 4 positions is the normal route of 7 sections, with BitZ Metal. Before the change, the previous remeasurement was referred to.

| Configuration | proof generation | Trace | Verification from file | Peak physical memory |
|---|---:|---:|---:|---:|
| Remeasurement before change | 366.14 seconds | 50.25 seconds | 27.61 seconds | 4.22 GiB |
| After change | 347.67 seconds | 39.11 seconds | 27.50 seconds | 4.35 GiB |

Verification from the file was successful. SHA-256 `4f64205a20ce83ded0425844df291d01f9123ac9b15ab1d053193644ee99a060` of Top-8 and proof file matched before change. The time for the entire layer that combines the prototype that precedes the next Lookup and this change has not been measured.

#### Measurement that combines Trace acceleration and Lookup pre-execution

To `997fd0e31`, which sped up Trace, we added a process that precedes Lookup for the next 4 layers by one section while BitZ for the previous 4 layers is being executed, making it a normal route. Qwen3-0.6B, total 28 layers, 1,024 tokens of input A, Top-8 in the last 4 positions, M3 Pro, Rayon 11 thread, BitZ Metal included. Once for each configuration. The comparison source is actual measurement of all layers when Trace is accelerated.

| Configuration | proof generation | Verification from file | Peak physical memory | Average non-Atlas CPU |
|---|---:|---:|---:|---:|
| Trace acceleration only | 347.67 seconds | 27.50 seconds | 4.35 GiB | 0.60 core minutes |
| Trace acceleration and Lookup advance | 338.51 seconds | 26.94 seconds | 4.45 GiB | 0.43 core minutes |

The overlap between Lookup and BitZ is 53.01 seconds. The SHA-256 and Top-8 of the proof file matched the Trace acceleration only version and the previous Lookup predecessor.

During the 39.45 seconds of Trace, there were 27 sections where the layer output and proof data were serialized and written to the temporary file, for a total of 6.17 seconds. The last layer is placed in memory. The average CPU of Atlas during export is 1.15 cores, and 7.89 cores at other times. Out of 5.90 seconds that was less than 2 cores in Trace, 5.64 seconds were being written. Since serialization and file writing are included in the same interval, the writing wait time to the SSD is not separated.

####  Serial processing and latency throughout proof generation

Added only measurement to `19f52427c`, and executed once with Qwen3-0.6B, 28 layers in total, 1,024 tokens of input A, Top-8 in the last 4 positions, Rayon 11 threads, and BitZ Metal. Since the stack was also sampled along the way, this time of 351.56 seconds will not be used as the standard for speed comparison. The generated proof and Top-8 matched the previous one, and the verification was successful. No changes for measurement are left in the main implementation.

| Process | Total actual time or interval | Breakdown |
|---|---:|---|
| layer data export | 6.34 seconds | 27 layers, average 273.02 MiB on file, maximum 288.13 MiB, total 7.20 GiB |
| Add the value used for proof to another temporary file | 2.93 seconds | 49,938 times, total 6.03 GiB. Excludes compression calculations |
| First commit | 15.79 seconds | 2.17-2.32 seconds every 4 layers |
| Late recommitment | 31.05 seconds | 238 groups. Contains an interval parallel to evaluation proof |
| Summary of evaluation requests in the second half | 27.68 seconds | Includes records of evaluation requests for each group, PoW, and preparation of coefficients |
| Exporting each BitZ evaluation proof | 2.17 seconds | 238 groups |
| Final metadata export and file confirmation | 10.03 seconds | After the final BitZ evaluation proof |
| Time spent waiting for lookahead completion in reverse order proof | 0.0014 seconds | Total of 27 joins |
| Top-8 selection and proof recording | 0.065 seconds | Last 4 positions out of 1,024 tokens |

Trace and first commit are serial. Among the commits for each 4 layers, inputs were completed in 5 sections corresponding to layers 5 to 24 during the remaining forward pass, which took a total of 11.44 seconds in the original measurement. The first 4 layers sections contain the final Norm and Top-8 columns. Currently, all columns are written to the same temporary file, closed, and then mapped for reading, so if you want to move forward the commit, you need a configuration to safely read the finished range. This is a candidate for moving forward based on dependencies, and is not an actual measurement of time savings.

The long trough, less than two cores long, came just after BitZ's 66, 100, and 167 groups ended. The lengths of the valleys are 2.32, 2.16, and 1.75 seconds, respectively. Both meetings overlapped with the compilation of the next group's evaluation request. In a 5-second stack sample that included just after the 167 group, 1,603 out of 1,604 samples of this process were in Jolt's PoW, and almost all were nonce searches. During this time, recommitment and row dimension Sumcheck are not working. There is room to parallelize candidate search without changing the difficulty level or proof conditions of the applicable PoW. We have not individually timed whether there is a similar level of PoW in other valleys.

Write the final metadata directly to the output destination using `serialize_into`. 10.03 seconds is the combined time for serialization and writing. A candidate is whether small writes can be grouped together by passing the file output through a buffer. The costs of waiting for writing to the SSD and serialization costs are not separated.

#### PoW parallel exploration and proof file buffer writing

Comparison of Qwen3-0.6B with 28 layers, 1,024 tokens, Top-8 in the last 4 positions, Rayon 11 threads, and BitZ Metal. The comparison source is the normal measurement of `19f52427c`. Once for each configuration. The generated proof 2,065,843,673 bytes of SHA-256 and Top-8 output matched before and after, and verification from the file was also successful.

| Indicators | Before change | After change |
|---|---:|---:|
| proof generation | 338.51 seconds | 336.70 seconds |
| Verification | 26.94 seconds | 26.98 seconds |
| Process Peak Physical Memory | 4.45 GiB | 4.50 GiB |
| Time when CPU usage was less than 2 cores during BitZ | 9.58 seconds | 1.58 seconds |
| Longest continuous low operation during BitZ | 2.34 seconds | 0.27 seconds |
| Proof file metadata output and confirmation | 10.03 seconds (when investigating serial processing) | 0.021 seconds |

PoW is applied to search when mixing evaluation. If 15 bits or more and multiple Rayon threads can be used, examine candidates in parallel and use the first nonce that passes in the same order as before. The round placement, difficulty level, candidate range, and verification process are the same. The intervals from the end of the 66th, 100th, and 167th groups to the end of the next group were 3.09 → 1.27 seconds, 3.41 → 1.40 seconds, and 2.59 → 1.23 seconds. Process CPU was sampled approximately every 50 milliseconds. The forward pass and first commit took 58.39 seconds compared to 54.65 seconds in the regular version, so a stable speedup rate cannot be determined from the overall difference of 1.81 seconds.

Early commit was measured using a separate prototype. When the commits for the 4 layers that have been written are repeated one by one with a forward pass, the commit time after the forward pass decreased from 15.21 seconds to 4.54 seconds, while the forward pass increased from 39.45 seconds to 51.01 seconds. The total time for both processes increased by approximately 0.9 seconds. The measurement was discontinued after the target section was completed, and the preceding processing was removed.

In trials using write and PoW parallelization, 1,383 PoWs entered the parallel search, the median time was 2.9 ms, and 81 times were longer than 50 ms. The total time for PoW is 25.99 seconds, which overlaps with other proof processing. When using a GPU, we compare the shortening of long searches and the overall impact on GKR of BitZ using the same GPU.

#### Comparison of all 28 layers with only file writing changed

Using the same model, input, Top-8, and number of threads, we reverted PoW to traditional serial search and remeasured it. In this trial, only buffer writing was left. Run each configuration once at a different time. SHA-256 and Top-8 of the proof matched in all trials, and verification from the file was successful.

| Configuration | proof generation | forward pass and first commit | reverse order proof and BitZ | end of chain to end of BitZ | peak physical memory |
|---|---:|---:|---:|---:|---:|
| Before change | 338.51 seconds | 54.65 seconds | 275.70 seconds | 99.62 seconds | 4.45 GiB |
| Write and PoW parallelization | 336.70 seconds | 58.39 seconds | 278.16 seconds | 97.98 seconds | 4.50 GiB |
| Write only | 348.24 seconds | 58.78 seconds | 289.29 seconds | 103.31 seconds | 4.39 GiB |

With a write-only configuration, the final metadata output and file confirmation takes 0.0165 seconds. In a survey of serial processing before the change, it was 10.03 seconds. The overall write-only time was 9.73 seconds longer, and this single-shot comparison did not show any reduction in generation time. There was a difference even before the final metadata processing, and the average CPU other than Atlas during the first commit was 0.73 cores before the change, and 2.17 cores for writes only. The external load is an estimate based on the difference in CPU usage between the Mac as a whole and Atlas, and does not account for all the differences between each configuration.

For both the before change and the write only, 114/238 groups were completed at the end of the Sumcheck chain between layers, and the remaining 124 groups took about 100 seconds. Currently, preparations for the next group are underway while processing evaluation proof. There was one concurrent execution of the evaluation proof itself. The old configuration with the first 8 layers reduced the time by 6.93 seconds with two concurrent executions, but the current configuration with all 28 layers that increases the concurrent actual row count only after the chain ends has not been measured.

#### Default configuration selected from measurements of all 28 layers

Input A has 1,024 tokens, 28 layers in total, and Top-8 included, and the existing configuration with the shortest generation time of 336.70 seconds has been set as the default. File writes maintain buffers and return long PoW CPU parallel searches used for mixed evaluation. No prototypes other than these two were used. The proof generation source is the same as `c8c17aadb`, which recorded 336.70 seconds.

- Buffer writing speeds up final metadata output and file commit.
- The parallel version of PoW was chosen in comparison with a serial version of PoW using the same buffer writes. The generation time is 348.24 seconds to 336.70 seconds, and the total BitZ interval is 267.26 seconds to 256.55 seconds. Each comparison is made once and includes differences in background loading. 11.54 seconds cannot be considered as the effect of PoW alone.
- A prototype that processes two BitZ concurrently before the first commit and after the Sumcheck chain between layers is completed is not included.

#### All 28 layers after consolidating the streaming path

Measured once with `2355c903f`, Qwen3-0.6B, 1,024 tokens of input A, Top-8 in the last 4 positions, M3 Pro, Rayon 11 thread, BitZ Metal. The comparison source is the trial of 336.70 seconds before sorting. Spotlight indexing is disabled in both attempts. Measurement tests and development dependencies were temporarily restored and removed from the work tree before execution.

| Process | Before sorting | After sorting |
|---|---:|---:|
| proof generation | 336.70 seconds | 335.12 seconds |
| forward pass | 41.68 seconds | 42.34 seconds |
| First commit | 16.71 seconds | 15.57 seconds |
| reverse order proof and BitZ | 278.16 seconds | 277.05 seconds |
| Total of BitZ section | 256.55 seconds | 256.76 seconds |
| Verification | 26.98 seconds | 27.21 seconds |
| Peak Physical Memory | 4.50 GiB | 4.42 GiB |

The results of Top-8 and the SHA-256 proof of 2,065,843,673 bytes match before sorting, and verification from the file was also successful. The difference of 1.58 seconds is 0.47%, and since each time is once, it cannot be considered as a speedup due to organization. When the Sumcheck chain between layers was completed 237.39 seconds after the start of the forward pass, 120 groups remained out of the 238 groups of BitZ. The final file confirmation took 0.018 seconds.

#### Selecting 64-bit projection accumulators from public weight bounds

With Qwen3-0.6B's 14-bit fixed-point public weights, all 344,064 output rows of the 196 projection matrices can be the sum of products of any `i32` input with `i64`. The row sum of absolute weights is up to 3,206,561, and the upper bound is `i64::MAX / 2^31 = 4,294,967,295`. This judgment was made during model construction, and a prototype was compared in which the width judgment for each token was omitted in the forward pass.

Total 28 layers, 1,024 tokens, Rayon 11 threads. Using the same `build-fast` binary, it was executed in the same order as before, with predetermination, runtime determination, runtime determination, and predetermination. It was measured after loading the weights and stopped until the output of the final normalization.

| Method | Model building | forward pass | average of total |
|---|---:|---:|---:|
| Runtime judgment | 7.749 seconds, 7.653 seconds | 38.363 seconds, 39.258 seconds | 46.512 seconds |
| Preliminary judgment | 7.623 seconds, 7.779 seconds | 40.951 seconds, 38.615 seconds | 47.484 seconds |

All outputs of the final normalization matched byte-for-byte all four times. Approximately 352 million width checks are eliminated in the preliminary judgment, but the sum of products of projection, which is approximately 451 billion terms, remains the same. The comparison did not show any speedup, so the prototype was not adopted.

#### Rewritten version with 5,519 lines

Qwen3-0.6B total 28 layers, 1,024 tokens of input A, Top-8 in the last 4 positions. M3 Pro with Rayon 11 thread and BitZ Metal. The old version used the saved measurements, and the new version was measured once. Spotlight indexing is disabled in both. The amount of code is after normal Rustfmt formatting, excluding tests, dependent sources, and test module declarations.

| Process | Old edition | New edition |
|---|---:|---:|
| proof generation | 335.120 seconds | 336.045 seconds |
| forward pass | 42.343 seconds | 48.712 seconds |
| Total of layer trace writes | 7.09 seconds | 12.46 seconds |
| First commit | 15.572 seconds | 14.846 seconds |
| reverse order proof and BitZ | 277.050 seconds | 272.323 seconds |
| Total of BitZ section | 256.764 seconds | 252.875 seconds |
| Verification | 27.207 seconds | 26.453 seconds |
| Peak Physical Memory | 4.42 GiB | 4.37 GiB |

 The difference in proof generation is 0.924 seconds (0.28%). Total generation and validation time is 362.327 seconds to 362.498 seconds. Each comparison was made once, and the reproducibility of the difference was not measured. The results of Top-8 and SHA-256 of the proof of 2,065,843,673 bytes matched.

The new version of Sumcheck chain finished in 237.76 seconds from the start of the forward pass. The old version was 237.39 seconds. The layer trace took 5.37 seconds longer to write, and the reverse order proof and BitZ took 4.73 seconds less. When evaluating the difference in forward passes, it is necessary to separately look at the writing of temporary files.

####  Re-measure layer trace export

All 28 layers of the same Qwen3-0.6B, 1,024 tokens of input A, and 14 bits of the fractional part were measured twice for each version using the same M3 Pro and Rayon 11 thread. I built each version with the same optimization settings and ran only forward pass. Writing and position acquisition of `File` were individually timed under `BufWriter` for layer tracing. The rest includes encoding, copying to the buffer, and measurement processing. The file writing time is the time from calling `File` to returning, and does not measure the persistence time to the SSD.

| Execution order | Version | forward pass | layer Trace write | File write | Encoding buffer, etc. | Write call | layer Number of trace bytes |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Old version `f14dc920a` | 48.72 seconds | 10.650 seconds | 8.847 seconds | 1.803 seconds | 943,590 | 7,729,510,845 |
| 2 | Rewrite `99279e815` | 37.74 seconds | 6.612 seconds | 4.725 seconds | 1.887 seconds | 943,590 | 7,729,620,654 |
| 3 | Batch write `6cc01d8ef` | 34.12 seconds | 2.960 seconds | 2.958 seconds | 0.002 seconds | 10,131 | 7,503,034,062 |
| 4 | Rewrite `99279e815` | 37.64 seconds | 6.299 seconds | 4.406 seconds | 1.893 seconds | 943,590 | 7,729,620,654 |
| 5 | Old version `f14dc920a` | 40.41 seconds | 6.266 seconds | 4.454 seconds | 1.812 seconds | 943,590 | 7,729,510,845 |
| 6 | Batch write `6cc01d8ef` | 33.99 seconds | 2.996 seconds | 2.994 seconds | 0.002 seconds | 10,131 | 7,503,034,062 |

In two trials of the old version itself, the writing time varied by 4.38 seconds, and the breakdown of file writing varied by 4.39 seconds. The number of write calls for the old version and the rewrite is the same, and the difference in encode buffer etc. is about 0.08 seconds. The previous increase of 5.37 seconds was not repeated, and this time the variation in units of several seconds was concentrated in the file writing section. There was no timing during the previous execution, so it is not possible to determine the cause of the delay in writing the file at that time.

After batch writing, the writing time was reduced by approximately 3.3 to 3.7 seconds compared to immediately after rewriting. Write calls are reduced by about 99% and the layer trace is about 216 MiB smaller. The entire proof generation was not re-measured.

#### Pack Attention Lookup addresses directly from original array

Qwen3-0.6B total 28 layers, 1,024 tokens of input A, 14-bit fractional part, M3 Pro, Rayon 11 threads. Only the forward pass was measured in the order before the change, after the change, after the change, and before the change. Timing of Lookup records includes creating the unmodified tile array, parallel packing, and writing out compressed addresses. CPU usage was collected for the Atlas process at approximately 50 ms intervals.

| Execution order | Version | forward pass | layer forward pass excluding trace export | Attention Lookup record | Average CPU | Less than 2 cores |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Before change | 35.10 seconds | 31.49 seconds | 1.494 seconds | 7.10 core minutes | 3.29 seconds |
| 2 | Direct pack | 33.58 seconds | 30.65 seconds | 1.012 seconds | 7.40 core minutes | 2.34 seconds |
| 3 | Direct pack | 33.57 seconds | 30.63 seconds | 1.041 seconds | 7.40 core minutes | 2.50 seconds |
| 4 | Before change | 34.13 seconds | 31.23 seconds | 1.525 seconds | 7.32 core minutes | 2.59 seconds |

Removed the temporary array that was creating a total of 952 MiB for Attention tiles. The number of layer trace bytes and the number of write calls matched before and after the change. Attention Lookup records were reduced by an average of 0.48 seconds. Excluding the time to write the layer trace, the forward pass was reduced by an average of 0.72 seconds. The time difference of less than 2 cores also includes variations in file writing time. The entire proof generation was not re-measured.

#### Trace when MLP projection is calculated using Metal

The standard is `8eccc507a`. We compared only the forward pass with Qwen3-0.6B's real model weights, 28 layers in total, 1,024 tokens of input A, 14-bit fractional part, M3 Pro, and Rayon 11 threads. The temporary build Metal version replaced MLP's up, gate, and down projections. Divided into signed 7-bit digits, the sum of products for each digit is calculated using MPS's FP32 matrix product, and after recombining into a 64-bit integer, creates the same output and remainder as the CPU version. We limited the sum of products for each digit to the range that can be expressed as an integer in FP32, and checked that the resynthesis and bias fit within signed 64 bits using the upper bound of the actual input and weights. MLP projection time includes GPU buffer preparation, synchronization, and result retrieval.

In another matching run, the rounded output and remainder were compared with the CPU version for 84 projections and 205,520,896 elements, and they matched. There are 3 projections where the absolute value of the input is greater than 23 bits, with a maximum of 61,053,805 fixed-point integers. The first prototype stopped midway because it limited the absolute value of the input to 23 bits. We removed this fixed upper bound, selected the number of digits according to the value, and checked the upper bound of the sum of products. The hashes of the final normalization output matched in the following four trials.

| Execution order | Path | Entire Trace | MLP projection | Execution on GPU | Export layer trace | Export compressed witness | Remaining Trace |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | CPU | 34.52 seconds | 7.55 seconds | N/A | 3.49 seconds | 3.09 seconds | 20.39 seconds |
| 2 | Metal | 31.02 seconds | 2.65 seconds | 1.61 seconds | 3.64 seconds | 4.10 seconds | 20.63 seconds |
| 3 | Metal | 28.99 seconds | 2.28 seconds | 1.57 seconds | 2.98 seconds | 3.24 seconds | 20.49 seconds |
| 4 | CPU | 34.65 seconds | 7.65 seconds | N/A | 3.26 seconds | 3.17 seconds | 20.58 seconds |

In the four trials in which the breakdown was taken, the average of MLP projection decreased from 7.60 seconds to 2.46 seconds, and the average of the entire trace decreased from 34.59 seconds to 30.00 seconds. Of the 2.03 second change in the entire Trace between the two Metal trials, approximately 1.51 seconds was due to writing two types of temporary files, and approximately 0.37 seconds was due to projection. In the comparison that was made earlier without separating the export, CPU Trace was 33.37 to 37.11 seconds, and Metal was 30.43 to 34.90 seconds. Incorporation into the default route, proof generation/verification, and comparison of peak physical memory are not performed.

#### Calculate Attention projection collectively using Metal

Same Qwen3-0.6B total 28 layers, 1,024 tokens of input A, 14-bit fractional part, M3 Pro, Rayon 11 threads. Based on the configuration in which the MLP projection is set to Metal, Q, K, and V are combined into one matrix product, and the output projection is also moved to Metal. In the configuration in which an internal sum of products was added, QKᵀ and P×V were each calculated once for two heads that referenced the same K and V. The prototype QKᵀ applies a mask after creating a square matrix. P×V uses a dense probability matrix that includes mask positions. Softmax was calculated by CPU. The output/remainder was compared with the CPU operation in all 28 layers, and they matched, including the position where the causal mask becomes zero. The execution order is base, projection addition, internal sum of products addition, internal sum of products addition, projection addition, base. Shows the average of two trials for each configuration.

| Processing calculated with Metal | Entire Trace | Trace excluding temporary file writing | Q, K, and V preparation and projection/recording | Output projection/recording | Attention head processing |
|---|---:|---:|---:|---:|---:|
| MLP projection | 29.33 seconds | 23.60 seconds | 8.33 seconds | 1.71 seconds | 9.55 seconds |
| MLP projection, Q, K, V and output projection | 26.91 seconds | 20.07 seconds | 6.08 seconds | 0.67 seconds | 9.70 seconds |
| Add QKᵀ and P×V to above | 28.20 seconds | 20.76 seconds | 6.32 seconds | 0.67 seconds | 10.31 seconds |

With the addition of Q, K, V and output projection, Trace improved by an average of 2.42 seconds. Excluding writing to temporary file, the time is reduced by 3.53 seconds. Adding QKᵀ and P×V increased the time by 0.69 seconds even excluding the start time. The internal sum of products additional configuration has a total of 448 GPU calls in units of 2 heads, passing the QKᵀ results to Softmax on the CPU and passing the probabilities back to the GPU for P×V. Sum of products only within the mask and Softmax on the GPU are not considered this time. Incorporation into the default route, proof generation/verification, and comparison of peak physical memory are not performed.

#### Overlapping Metal's forward pass and the first BitZ commit

Same Qwen3-0.6B total 28 layers, 1,024 tokens in input A, Top-8 in the last 4 positions, 14-bit fractional part, M3 Pro. MLP projection and Attention Q, K, V, and output projection are calculated with Metal, and the forward pass side is Rayon 11 thread. The time was measured from the start of Trace to the completion of the first commit including the Top-8 witness. In the prototype for comparison, the witness files were closed for each 4 layers and mapped as read-only. The first 4 layers files were closed after adding the final Norm and Top-8. All witness file maps were retained until the end of the measurement, including the section where the pre-commit was completed.

To bring it forward, we used three dedicated CPU threads and committed one group at a time. Restricted configuration starts a new group only during a call to Metal projection. Complete the process that has already started. The remaining groups after Trace were processed using the normal 11 threads. The execution order is single file, split only, limited, continuous, continuous, limited, split only, single file. Shows the average of two trials each.

| Configuration | Trace and Top-8 Records | First Commit Remaining | Total | Number of Completed Commits During Trace | Peak Physical Memory |
|---|---:|---:|---:|---:|---:|
| Single file, no advance | 26.45 seconds | 15.22 seconds | 41.67 seconds | 0 | 2.91~3.01 GiB |
| File division in units of 4 layers, no advance schedule | 26.37 seconds | 14.93 seconds | 41.29 seconds | 0 | 2.91 to 2.97 GiB |
| Starts only during Metal call | 27.33 seconds | 11.87 seconds | 39.20 seconds | 52~53 | 2.91~2.95 GiB |
| Starts as soon as witnesses are available | 28.32 seconds | 6.07 seconds | 34.39 seconds | 139~140 | 2.96~3.04 GiB |

In the continuous processing configuration, compared to the serial version of the same file division, the trace time increased by 1.95 seconds, the remaining commit time decreased by 8.85 seconds, and the total time was reduced by 6.90 seconds. In all 8 trials, the 238 routes matched, including the order, and the Top-8 output hashes also matched. The measurement is up to the first commit and does not include the second half of proof processing, verification, or the peak memory of the entire proof.

#### Full-run CPU tracing with early initial commitments

Total 28 layers of Qwen3-0.6B, 1,024 tokens of input A, Top-8 in the last 4 positions, M3 Pro, Rayon 11 threads. Trace was executed on the CPU for both, and BitZ's Metal route and 2 group parallelism after the chain ended were enabled. Before the change, this is an actual measurement when comparing two groups of parallelization, and after the change, the first commit is brought forward in the main implementation. Once for each edition. For proof generation, except for weight loading, verification time and SHA-256 calculation are timed separately.

| Indicator | Not brought forward | With brought forward |
|---|---:|---:|
| Trace | 34.17 seconds | 44.98 seconds |
| First commit after Trace | 16.90 seconds | 4.73 seconds |
| Total of the above two sections | 51.07 seconds | 49.71 seconds |
| BitZ after chain ends | 96.74 seconds | 93.09 seconds |
| proof generation | 322.33 seconds | 315.88 seconds |
| Verification | 26.77 seconds | 26.91 seconds |
| Peak Physical Memory | 4.17 GiB | 4.19 GiB |

The generated proof file is 2,065,843,673 bytes, SHA-256 matches, and Top-8 is also the same. Both versions were successfully tested. Of the 10.81 second increase in Trace, the layer trace export section increased from 3.51 seconds to 5.59 seconds, and the remaining 8.73 seconds were outside that section. The time taken to finish writing the 8th layer, which starts the pre-commit, is 9.34 seconds and 10.42 seconds. After that, the times until the end of the Trace were 24.83 seconds and 34.56 seconds. The average CPU during Trace was 7.26 cores and 7.21 cores. Our results indicate that trace and commit may compete for resources, but the contributions of CPU, memory bandwidth, and writing to the witness file are not separated. The reduction in the first half was 1.36 seconds, and the difference in overall generation of 6.45 seconds includes the change in the second half.

#### CPU-trace stages slowed by early initial commitments

With the same model, input, and machine, the same measurement binary was used from the start of Trace to the completion of all initial commits including Top-8. 1 time each at the beginning and end for non-advancing, and 1 time each for other configurations. The projection of Trace, bit filling and bit width scanning of witness, and writing to two types of temporary files were timed separately. In all trials, 238 commitment routes were matched in the same order. The second half of proof generation is not executed.

| Trace / Number of threads in preceding commits | Trace | Commits remaining after Trace | Entire first half | Commits started during Trace |
|---|---:|---:|---:|---:|
| 11 / 0 (average of 2 times) | 34.95 seconds | 15.69 seconds | 50.71 seconds | 0 groups |
| 11 / 1 | 38.01 seconds | 12.53 seconds | 50.62 seconds | 57 groups |
| 11 / 2 | 39.72 seconds | 10.51 seconds | 50.31 seconds | 104 groups |
| 11 / 3 | 40.91 seconds | 6.55 seconds | 47.59 seconds | 148 groups |
| 8 / 3 | 42.82 seconds | 5.45 seconds | 48.41 seconds | 170 groups |

The difference between 11/3 and the average without front-loading is an increase of 5.96 seconds in Trace and a decrease of 3.12 seconds in the first half. The increase in Trace was 3.04 seconds for projection, 1.78 seconds for witness pack and width scan, and 1.24 seconds for other things, and the total file writing decreased by 0.19 seconds. There was a 0.22 second difference until the 8th layer, where advance commits could be started, and a 5.74 second difference after that. Even with 8/3, which kept the total number of threads to 11, Trace did not become faster. The main explanation is that the trace side and the commit side share the CPU and memory bandwidth, and the contributions of core allocation and memory bandwidth are not separated.

#### Full-run measurement combining Metal projections and early commitments

Qwen3-0.6B total 28 layers, 1,024 tokens of input A, Top-8 in the last 4 positions. M3 Pro, Rayon 11 thread. Both included an early first commit and a two-group parallel version after the end of the Sumcheck chain, using BitZ Metal. The CPU version uses the previous measurement. In the Metal version, a large MLP projection, a projection that combines Attention's Q, K, and V, and an output projection were executed on Metal, and 140 successes were recorded. Once for each edition.

| Metrics | CPU projection | Metal projection |
|---|---:|---:|
| Trace | 44.98 seconds | 37.93 seconds |
| Export layer trace | 5.59 seconds | 9.35 seconds |
| First commit after Trace | 4.73 seconds | 6.72 seconds |
| Trace + first commit | 49.71 seconds | 44.65 seconds |
| BitZ after chain ends | 93.09 seconds | 93.68 seconds |
| proof generation | 315.88 seconds | 310.27 seconds |
| Verification | 26.91 seconds | 26.94 seconds |
| Peak Physical Memory | 4.19 GiB | 4.27 GiB |

 The proof size is 2,065,843,673 bytes, SHA-256 and Top-8 match, and verification was successful. Generation time was reduced by 5.61 seconds. The difference between Trace and the first half prototype, where the first commit time was 34.39 seconds, was 10.26 seconds, and the average time to write a layer trace was 9.35 seconds, compared to the prototype's average 2.97 seconds. Other causes of differences are not isolated.

####  Overlap layer trace export with next layer calculation

Qwen3-0.6B total 28 layers, 1,024 tokens of input A, Top-8 in the last 4 positions. M3 Pro, Rayon 11 thread, Metal projection, first commit brought forward and BitZ 2 group parallel after the chain ends are both used. Once for each configuration. After the change, layer tracing and output will be written sequentially in a dedicated thread. While writing one layer, calculate the next layer, and if the writing cannot catch up, wait until the next layer is passed.

| Index | Serial export | Parallel export |
|---|---:|---:|
| Trace | 39.03 seconds | 25.19 seconds |
| Total time to export layer trace | 9.78 seconds | 4.85 seconds |
| First commit after Trace | 6.45 seconds | 10.01 seconds |
| From start of Trace to end of first commit | 45.57 seconds | 35.28 seconds |
| From start of Trace to end of Sumcheck chain | 216.48 seconds | 205.75 seconds |
| proof generation | 308.45 seconds | 298.80 seconds |
| Verification | 26.46 seconds | 26.22 seconds |
| Peak Physical Memory | 4.27 GiB | 4.31 GiB |

 Proof generation was 9.65 seconds, and with verification included it was 9.88 seconds shorter. The time when the CPU usage during Trace was less than 2 cores was reduced from 7.96 seconds to 0.92 seconds. The total waiting time for parallel version delivery and final export is less than 1 millisecond. The export time of the parallel version overlaps with the calculation of the next layer, so it is not added to the Trace time. The reduction after the first commit is 10.28 seconds. SHA-256 of proof 2,065,843,673 bytes and Top-8 match, and both verifications were successful.

#### Prototype that overlaps the export of compressed witness with the next calculation

We measured proof generation up to the completion of the first commit, including all 28 layers of Qwen3-0.6B, 1,024 tokens of input A, and Top-8 in the last four positions. M3 Pro, Rayon 11 thread. Metal projection, early initial commit, and parallel export of layer trace are valid for both. The prototype passed ownership of the bit-filled buffer to another thread and allowed the file to finish writing before being mapped. The queue capacity is zero.

| Execution order | Witness export | Trace | Total time to export layer Trace | First commit after Trace | Until completion of first commit | Peak physical memory |
|---|---|---:|---:|---:|---:|---:|
| 1 | Series | 33.42 seconds | 14.66 seconds | 9.98 seconds | 43.61 seconds | 2.88 GiB |
| 2 | Concurrent | 22.78 seconds | 3.61 seconds | 10.87 seconds | 33.85 seconds | 2.95 GiB |
| 3 | Concurrent | 22.36 seconds | 3.48 seconds | 10.62 seconds | 33.17 seconds | 2.88 GiB |
| 4 | Series | 24.58 seconds | 3.62 seconds | 9.64 seconds | 34.40 seconds | 3.00 GiB |

The 238 commitment routes in 4 trials matched, including the order. In the first serial trial, the time to write layer Trace, which was not subject to change, was longer than in the other trials. This time can overlap with calculations, so do not subtract the difference directly from the total. In the remaining three trials where the layer Trace writing time was close, the difference from the serial trial was 0.55 to 1.23 seconds. The prototype was not adopted because it would add 45 lines. Proof generation and verification after the first commit are not measured.

#### Retaining the commitment of the first BitZ group to be opened

Includes the first 8 layers of Qwen3-0.6B, 1,024 tokens of input A, and Top-8 in the last 4 positions. M3 Pro, Rayon 11 thread, Metal projection. Bringing forward the first commit, parallel export of layer Trace, and parallel BitZ 2 group after chain completion are valid for both. Once for each configuration. Of the first 4 layers opened, the data of the first commit was retained in group order. The upper bound calculated from the bit string, codeword, and Merkle tree size is 1 GiB. The trial yielded 1,008 MiB in 9 groups. This estimate does not include excess codeword buffer capacity or other work areas, and peak physical memory is measured separately.

| Indicators | Conventional | 9 groups maintained |
|---|---:|---:|
| proof generation | 84.58 seconds | 83.21 seconds |
| recommitment times | 68 | 59 |
| Total repack and recommitment | 12.21 seconds | 9.46 seconds |
| BitZ opening section for the first 4 layers | 32.39 seconds | 33.11 seconds |
| Verification | 7.47 seconds | 7.53 seconds |
| Peak physical memory | 2.62 GiB | 3.46 GiB |

 Recommitment timing decreased by 2.75 seconds. Since it overlaps with the opening of the previous group, the difference in total time does not correspond to the reduction in proof generation. Although the opening for the first four layers started 1.61 seconds earlier, the section itself was not shortened. The 1.37 second difference in overall proof generation cannot be attributed to commit retention alone. SHA-256 of Top-8 and proof file match, and verification was successful for both. We decided not to adopt it because it would increase memory by 0.85 GiB and require 43 additional lines of implementation. All 28 layers were not measured.

#### Comparison of the original Atlas ONNX route and all 12 layers of BGE

All 12 layers of BGE-small-en-v1.5, M3 Pro, Rayon 11 threads, 14-bit fractional part. The original route used the same ONNX implementation as `637cad537` in `origin/main` and used Atlas' default BitZ, and the model-specific route used World BitZ in `3e8bb61b7`. Both were in the Cargo test profile at optimization level 3, using the same token ID, segment 0, all position valid inputs. The comparison target is the final hidden state of all tokens. Loading the weights and preprocessing were not timed, and both routes verified the proof output to memory. Median of 3 times for each condition. The peak is the physical memory of the whole process.

| Number of tokens | proof generation ONNX → dedicated | Generation time ratio dedicated / ONNX | verification ONNX → dedicated | peak ONNX → dedicated | proof size ONNX → dedicated |
|---|---:|---:|---:|---:|---:|
| 16 | 1.08 → 2.47 seconds | 2.28 times | 0.067 → 0.121 seconds | 0.46 → 0.71 GiB | 1.28 → 4.15 MiB |
| 32 | 1.75 → 3.18 seconds | 1.82 times | 0.073 → 0.154 seconds | 1.14 → 0.39 GiB | 1.35 → 7.30 MiB |
| 128 | 6.70 → 6.73 seconds | 1.00 times | 0.101 → 0.347 seconds | 6.48 → 0.72 GiB | 2.33 → 26.76 MiB |

The generation time for 128 tokens is 6.57 to 7.01 seconds on ONNX and 6.70 to 6.75 seconds on dedicated route. Median times including verification were 6.80 seconds and 7.08 seconds. The output of ONNX is padded to a width of 512, with all additional parts being zeros. The average absolute difference in the output compared with the original width of 384 is 9.2 to 9.8 as a 14-bit decimal integer, and approximately 0.00056 to 0.00060 as a real number. The 197 trained tensors of the model embedding/encoder matched the data with Safetensors, including 72 matrices transposed with ONNX. proof The target is the same output tensor, but the integer values do not match bit by bit. This is a BGE measurement, and this magnification is not applied to Qwen3's Top-8.

Additional execution was performed once each to determine the timing of each step with 16 and 128 tokens under the same conditions.

| Number of tokens | Route | Generation | Trace | Initial commit period | Model proof | Lookup | opening period |
|---|---|---:|---:|---:|---:|---:|---:|
| 16 | ONNX | 1.08 seconds | 0.15 seconds | 0.13 seconds | 0.36 seconds | Included in IOP | 0.42 seconds |
| 16 | Dedicated | 2.41 seconds | 0.10 seconds | 0.02 seconds | 1.67 seconds | 0.21 seconds | 0.79 seconds |
| 128 | ONNX | 6.83 seconds | 0.45 seconds | 1.22 seconds | 1.69 seconds | Included in IOP | 3.39 seconds |
| 128 | Dedicated | 6.68 seconds | 0.47 seconds | 0.16 seconds | 4.17 seconds | 0.71 seconds | 2.87 seconds |

The model proof on the ONNX side is the entire IOP, and the opening section includes the final opening Sumcheck. The dedicated route model proof is the sum of reverse order attention and MLP timekeeping, and overlaps with lookup and opening. A dedicated path of 128 tokens performs part of the initial commit during Trace. The main section where the difference was widened at 16 tokens was the reverse order proof, where the dedicated route attention alone accounted for 1.37 seconds. ONNX's BGE combines Softmax into each layer 1 operator and proofs the leading dimension together. In the dedicated path, each attention head is reduced individually. Method, field, and PoW costs are not separated separately.

ONNX side holds committed BitZ data of all models and performs one joint opening. In the dedicated path for this measurement, layer Trace was saved from 128 tokens to a file, and witness was processed in groups of 512 rows. BitZ opening has 3 groups of 16 tokens and 5 groups of 128 tokens. World BitZ outputs the folded values for each group in each column. We did not perform additional measurements to separate differences in memory and proof size by group shape and implementation.

#### Measurement with BGE’s 256 and 512 tokens

Measured using the same 12 layers of BGE-small-en-v1.5, M3 Pro, Rayon 11 threads, and 14-bit fractional part. I kept the beginning and end of the input used with 128 tokens, and extended the input by repeating the token string in between. The value of the current route is the median value of each three times, and the proof was successfully verified in all six times.

| number of tokens | route | proof generation | verification | peak physical memory | proof size |
|---|---|---:|---:|---:|---:|
| 256 | ONNX | Canceled due to swap increase | Not completed | Not measured | Not measured |
| 256 | Dedicated | 12.371 seconds | 0.789 seconds | 0.864 GiB | 71.713 MiB |
| 512 | Dedicated | 28.876 seconds | 2.018 seconds | 0.956 GiB | 193.517 MiB |

The ONNX path of 256 tokens was discontinued when the system-wide swap usage increased from 0 to approximately 1.18 GiB on an 18 GiB Mac. Since the ONNX route of 512 tokens was not executed, the speed ratio between old and new was not measured for either length. The generation time for 512 tokens for a dedicated route is 28.77-29.55 seconds, and the peak physical memory is 0.926-1.035 GiB. Increasing from 256 to 512 tokens increased current path generation time by 2.33 times, proof size by 2.70 times, and median peak physical memory by 1.11 times.

## Original data for measurement

Record the values needed to re-aggregate the comparison here. The number of seconds is the interval measurement of each trial. The peak is the physical memory usage of the measured process, and the bit array capacity is the PCS input after padding. 1 MiB is 2²⁰ bytes.

### Original measurement data for comparison of 512 rows/FP119

The decimal part is 14 bits. Using the same build on the CPU, I measured only the first layer and Top-K included in the first layer. Proof generation is `phase_verify_s - phase_loaded_s`, verification is `phase_done_s - phase_verify_s`. The trial calculation for all 28 layers is `27 × first layer only + including Top-K` for each index. The SHA-256 calculated by concatenating 1,024 input token IDs with one half-width space and without adding a trailing line feed is `13588a54268bb503143af05e80c7d8feb2c7a8abb5d93a37ccc1c176a524e67a`. The input token string itself is not included in the storage target.

<details>
<summary>TSV of reference measurement</summary>

```tsv
case	phase_loaded_s	phase_verify_s	phase_done_s	commit_s	model_reverse_s	pcs_open_s	pcs_proof_bytes	proof_payload_bytes	sumcheck_rounds	expected_pow_trials	explicit_pow_s	group_shapes_rows_x_columns	peak_footprint_bytes
body	4.339533	37.593923	39.209160	3.392764	10.384742	16.736451	107531680	107760593	2345	5974016	0.623815	512x524288*12,512x131072*1	3281413312
topk	4.199666	40.337262	43.108181	3.572087	11.936800	17.634628	113880696	114116497	2485	6301696	0.926623	512x524288*13	3105694784
```

</details>

### Original data for past comparisons

`bitz_mib` is the number of groups with the same capacity as the group capacity. For example, `32×14+16×1` has 14 groups of 32 MiB and 1 group of 16 MiB. `NA` is an item for which no value was obtained in that trial. The value is read within the comparison. The numbers `onehot3` and `onehot4` in the trial name are labels for the group settings for this comparison, and do not represent the bit width per address segment. The model main implementation of the old SiLU comparison is a measurement different from the current Top-K path. The proof was 37.16 seconds and 37.83 seconds for 3-bit separation and 4-bit separation for 4 threads, and 392 MiB and 416 MiB for bit array.

<details>
<summary>TSV of past performance comparison</summary>

```tsv
comparison	label	verified	model_output	bitz_mib	proof_s	verify_s	commit_s	lookup_s	link_s	reduce_s	gkr_s	bitz_prover_s	peak_footprint_gib	pcs_proof_bytes
Lookup address bit string	bitz-1024	True	3b69ba7815d1fa19	512×1	86.395743	1.7492799999999988	4.245683999999999	2.030851999999996	NA	2.698142	41.362369	45.533139	4.899474263191223	134770408
Lookup address bit string	bitz-512	True	d2ce058d616cfc8d	256×1	35.304195	0.8834349999999986	1.8525710000000002	0.763144999999998	NA	1.668626	15.882802	17.908246	3.588358998298645	67599476
Lookup address bit string	bitz-lookup-bits-1024	True	3b69ba7815d1fa19	512×1	94.93425699999999	1.698715000000007	4.619886000000001	9.897068000000004	7.90372	4.101298	39.964299	44.326695	4.864958584308624	134765224
Lookup address bit string	bitz-lookup-bits-512	True	d2ce058d616cfc8d	256×1	37.709666000000006	0.873784999999998	1.9957920000000007	3.50601	2.7038460000000004	1.585716	15.322265	17.401807	3.525721788406372	67604180
Lookup address bit string	bitz-lookup-groups-1024	True	3b69ba7815d1fa19	256×1+128×1	79.42470800000001	1.4375339999999994	4.4838640000000005	9.637785000000001	7.625803000000001	5.364159	25.097929	28.338611999999998	3.993679940700531	101609320
Lookup address bit string	bitz-lookup-groups-512	True	d2ce058d616cfc8d	128×1+64×1	31.35505	0.7394930000000031	1.9557280000000006	3.406236	2.635286	1.879362	9.422628	10.951994000000001	3.1291454434394836	51208872
Lookup expression and group composition	bitz-onehot3-1024	True	3b69ba7815d1fa19	512×1	85.87131099999999	1.738203999999996	4.254130999999999	2.009594	NA	2.729889	40.801247	45.059698	4.830595791339874	134770408
Lookup expression and group composition	bitz-onehot4-1024	True	3b69ba7815d1fa19	256×1+128×1+64×1+16×1	71.85063600000001	1.650497999999999	4.048012999999999	2.074280999999999	NA	3.216617	27.139511000000002	30.959328999999997	4.067975401878357	123340660
Lookup expression and group composition	bitz-onehot4-512	True	d2ce058d616cfc8d	128×1+64×1+2×1	28.732513	0.7548949999999977	1.8092940000000004	0.7722309999999979	NA	1.656148	9.709935999999999	11.368586999999998	3.0721532702445984	51969372
Lookup expression and group composition	bitz-partial16-1024	True	3b69ba7815d1fa19	256×1+128×1+16×1	76.73204	1.4968740000000054	4.335228000000001	8.354264	6.365449	3.929079	25.295714	28.547956	3.876110792160034	106139008
Lookup expression and group composition	bitz-partial2-512	True	d2ce058d616cfc8d	128×1+64×1	30.705165	0.7412890000000019	1.9145049999999992	3.0062169999999995	2.23116	1.597453	9.451253	11.022198	3.1177618503570557	51206184
Lookup expression and group composition	bitz-partial3-1024	True	3b69ba7815d1fa19	256×1+128×1+32×1	75.977802	1.526206000000002	4.265870000000001	7.246116000000001	5.130554999999999	3.6136600000000003	25.837842000000002	29.224731	4.138883113861084	110371328
group capacity	bitz-cap128-1024	True	3b69ba7815d1fa19	128×3+64×1+16×1	68.916027	1.6965260000000058	4.116709999999999	2.0045940000000044	NA	2.759956	24.054228	28.068040000000003	3.906154990196228	123753192
group capacity	bitz-cap16-1024	False	3b69ba7815d1fa19	NA	NA	NA	NA	NA	NA	NA	NA	NA	3.0534905791282654	NA
group capacity	bitz-cap16-512	True	d2ce058d616cfc8d	16×12+2×1	25.436714	0.7858410000000013	1.8172179999999996	0.8370549999999994	NA	2.092511	5.46659	7.418654	2.8965080976486206	55141556
group capacity	bitz-cap32-1024	True	3b69ba7815d1fa19	32×14+16×1	59.23462	1.715285999999999	4.115935999999998	2.037656999999996	NA	2.882497	14.894376000000001	18.638264	4.097362577915192	127171400
group capacity	bitz-cap32-512	True	d2ce058d616cfc8d	32×6+2×1	25.651312	0.7665649999999999	1.7750260000000004	0.7885530000000003	NA	1.761379	6.3792729999999995	7.960286	2.850472152233124	53327460
group capacity	bitz-cap64-1024	True	3b69ba7815d1fa19	64×7+16×1	63.381558000000005	1.6593819999999937	4.225083999999999	1.9687729999999988	NA	3.185427	18.583806	22.097184000000002	4.139248728752136	124919300
group capacity	bitz-cap64-512	True	d2ce058d616cfc8d	64×3+2×1	26.951049	0.7757450000000006	1.8217649999999992	0.8083120000000008	NA	1.3220049999999999	8.110198	9.652990999999998	3.0126593112945557	52352048
BitZ work area	bitz-cap64-buffer512-1024	True	3b69ba7815d1fa19	64×7+16×1	59.187528	1.6801900000000032	4.053046	1.988192000000005	NA	3.202213	14.766238	18.438344999999998	4.305188834667206	124919300
Original BitZ and patch	bitz-patch-1024	True	3b69ba7815d1fa19	32×14+16×1	49.793583999999996	5.183061000000002	4.139310999999999	1.9731349999999992	NA	2.818435	14.667029000000001	NA	4.147900760173798	492056080
Original BitZ and patch	bitz-patch-512	True	d2ce058d616cfc8d	32×6+2×1	20.919061	2.263618000000001	1.7908279999999994	0.7262599999999999	NA	1.228926	6.295267	NA	3.3364203572273254	205881404
Original BitZ and patch	bitz-stock-1024	True	3b69ba7815d1fa19	32×14+16×1	72.189014	5.255498000000003	4.2096589999999985	1.9563709999999972	NA	2.8733109999999997	20.524108000000002	NA	8.97663003206253	492056080
Original BitZ and patch	bitz-stock-512	True	d2ce058d616cfc8d	32×6+2×1	29.651116	2.351511000000002	1.7494310000000004	0.795081999999999	NA	1.282218	8.96429	NA	8.111271142959595	205881404
 projection kernel	bitz-batched-1024	True	3b69ba7815d1fa19	32×14+16×1	49.035334000000006	1.6992949999999993	4.094587000000001	2.0688840000000006	NA	2.9033939999999996	14.702678000000002	18.471072	4.309094190597534	127175720
 projection kernel	bitz-batched-512	True	d2ce058d616cfc8d	32×6+2×1	19.678803	0.776807999999999	1.7847160000000004	0.7607160000000004	NA	1.306475	6.299322999999999	7.843815	3.2637879848480225	53325412
 projection kernel	bitz-i64-1024	True	3b69ba7815d1fa19	32×14+16×1	49.868864	1.716555999999997	4.056032	2.0523450000000025	NA	2.9745379999999995	15.013022999999999	18.793321999999996	4.535290479660034	127178376
 projection kernel	bitz-i64-512	True	d2ce058d616cfc8d	32×6+2×1	19.735066	0.7697189999999985	1.7869479999999998	0.7738369999999986	NA	1.244169	6.303830000000001	7.912419	3.2735689878463745	53322212
 projection kernel	bitz-reference-1024	True	3b69ba7815d1fa19	32×14+16×1	59.340295	1.7079880000000003	4.107839	2.029916	NA	2.8692309999999996	14.92899	18.567697	4.247875392436981	127178376
 projection kernel	bitz-reference-512	True	d2ce058d616cfc8d	32×6+2×1	24.736102000000002	0.7589170000000003	1.7707560000000004	0.7747620000000026	NA	1.240465	6.279131	7.884778	3.2638644576072693	53322212
 Evaluation request pairing and number of threads	bitz-after-1024	True	3b69ba7815d1fa19	32×13	40.576794	4.679682999999997	3.8961120000000005	2.438627999999998	NA	4.461975	11.500172	NA	2.8342830538749695	441017568
 Evaluation request pairing and number of threads	bitz-after11-1024	True	3b69ba7815d1fa19	32×13	31.421858	4.956499999999998	3.756593999999999	1.4849069999999998	NA	4.532532	6.937281	NA	2.9722068905830383	441017568
 Evaluation request pairing and number of threads	bitz-before-1024	True	3b69ba7815d1fa19	32×14+16×1	41.073876	5.3001799999999974	4.081805	1.8321639999999988	NA	2.955749	13.32616	NA	2.9483270049095154	492054896
 Evaluation request pairing and number of threads	bitz-paired11-1024	True	3b69ba7815d1fa19	32×13	29.299036000000005	4.566223999999998	3.747394	1.4412330000000004	NA	2.792477	6.85718	NA	2.9371731281280518	441017568
 Evaluation request pairing and number of threads	bitz-paired4-1024	True	3b69ba7815d1fa19	32×13	39.524502999999996	4.821212000000003	3.908278000000001	2.4358119999999985	NA	2.814154	11.814183	NA	3.155785620212555	441017568
Number of tokens and causal attention	bitz-default-1024	True	3b69ba7815d1fa19	32×14+16×1	41.90431	5.219196999999994	4.077494	1.9589759999999998	NA	2.8718090000000003	13.193304999999999	NA	4.154781639575958	492054896
Number of tokens and causal attention	bitz-default-512	True	d2ce058d616cfc8d	32×6+2×1	17.643837	2.224846999999997	1.864751	0.7294909999999994	NA	1.215823	5.669961	NA	3.32796710729599	205880764
 Recalculation for each layer	bitz-full-64	True	525dffdb28666244	32×2+8×1	9.217323	2.1961950000000012	NA	NA	NA	0.41914999999999997	2.082551	NA	2.974557042121887	NA
 Recalculation for each layer	bitz-layered-64	True	525dffdb28666244	32×3	11.559661	2.400898999999999	NA	NA	NA	0.420152	2.482637	NA	2.9767541885375977	NA
SiLU lookup expression	bitz-silu3-1024	True	3b69ba7815d1fa19	32×12+8×1	37.163191999999995	4.574457000000002	3.4182229999999993	2.2241880000000016	NA	2.690125	11.091664999999999	NA	3.0135278701782227	415792200
SiLU lookup expression	bitz-silu3-11-1024	True	3b69ba7815d1fa19	32×12+8×1	28.962979999999998	4.431948000000002	3.4623919999999995	1.5542599999999993	NA	2.705487	6.882216	NA	2.983193278312683	415792200
SiLU lookup expression	bitz-silu4-1024	True	3b69ba7815d1fa19	32×13	37.829141	4.664655999999994	3.429194	2.214541999999998	NA	3.088764	11.252311	NA	2.9883355498313904	441022592
```

</details>

### Fixed-point layout and answer quality

<details>
<summary>Layout bit count and 6-question judgment</summary>

```tsv
fractional_bits	layers	raw_bits	allocated_bits
14	1	3715600384	4294967296
14	28	107963918336	137438953472
12	1	3578171392	4294967296
12	28	103576938496	137438953472
10	1	3343749120	4294967296
10	28	96474146816	137438953472
```

```tsv
prompt	BF16	frac14	frac12	frac10
instruction	correct	correct	correct	correct
france	correct	correct	correct	correct
dice	correct	correct	correct	correct
reading_ja	incorrect	incorrect	incorrect	incorrect
exception_choice	incorrect	incorrect	incorrect	incorrect
logic	incorrect	incorrect	incorrect	incorrect
```

</details>

### All logits measurement of old Akita

All have 151,936 vocabulary words. The evaluation proof interval is from its start time to the verification start time. The folding time is `fold` in the aggregate log, and does not include `fold_prepare`, which was recorded as a separate item.

| Token | Number of cells after logit padding | Number of groups in Akita | Interval of evaluation proof | recommitment | folding | Akita main implementation |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 16,777,216 | 50 | 15.825 seconds | 2.518 seconds | 1.917 seconds | 10.819 seconds |
| 512 | 134,217,728 | 72 | 91.637 seconds | 24.292 seconds | 17.095 seconds | 45.623 seconds |
| 2,048 | 536,870,912 | 73 | 379.046 seconds | 105.631 seconds | 89.56 seconds | 159.243 seconds |

## Fixes for the soundness and input-validation review of a15bb3f88

Added an independent challenge to Attention's Softmax row sum constraint. Update the proof format and primary transcript identifier to v2, and regenerate the proof. The Softmax table requires the last two values to match, and the activation table checks the condition that the addition result does not exceed i32, including the clamp interval, during model construction. The identity of a lookup is determined by its contents, not by its memory location.

The loader rejects sliding attention layer specifications, BERT decoder/cross attention, and non-sharing decoder output heads. The specified invalid Qwen dimension will not be replaced with the default value. CLI Top-K should be less than or equal to the number of vocabulary words. Sequence lengths whose padded MLP/output/attention shapes exceed the BitZ sequence upper bound are rejected during model construction. Support for column splitting of long sentences has not been added.

The verifier reads the footer after building the witness structure from the public model. First, check the number of widths and check the widths and BitZ arrangement. The remaining metadata is decoded within the byte upper bound calculated from the number of public witnesses and the number of variables. No changes have been made to the sequential verification format for all metadata. The upper bound is an expression with a margin, and is not truncated to the exact maximum size of each field.

After the fix, 23 tests with safetensors-weights enabled were successful. Additional tests check for independence coefficients, invalid custom tables, lookup identity by content, invalid number of footers, and rejection of unsupported checkpoint settings. End-to-end forgery tests from malicious witnesses and performance measurements after modification were not performed.

## Fixes for the additional review of fcb271381

footer reads widths only once and passes that value to both column alignment and transcript. The remaining messages, transcripts, and roots are read from the current position. Test this path with a regression test that uses Read + Seek to deny rereads.

Softmax constraint expressions use the same function in production and testing. We performed a mutation test to verify that the regression test fails when the output residual and the row sum residual are non-zero and cancel each other out, and the independent coefficients are removed. After restoring the coefficients, all tests were rerun.

Removed the BitZ column upper bound check that was applied to rows × rows of the entire Attention. Existing MLP/output columns and Group upper bound checks are maintained. We tested the construction of a small model of 16,385 tokens. Proof completion and performance of long inputs are not included in this test.

The activation table addition range check is applied only to the interval reached from the i32 input. One-element activation tables are rejected at construction time. Qwen settings that include rope_parameters are rejected at load time as unsupported, and are not replaced with top-level rope_theta.

25 tests were successful with safetensors-weights enabled. The main implementation and CLI are 5,830 lines long. Performance measurements were not performed.

## Prompt length and the generated-token proof scope

CLI specifies the decoder prompt length as `--prompt-tokens P`. The input is N tokens that are a concatenation of prompts and saved generated columns. Request 1 ≤ P < N, and set the target position of Top-K from P−1 starting from 0 to N−2. Proof the candidate that predicts each token of the generated parts N−P. Checking whether the actual generated token follows greedy or sampling rules has not been added to this CLI. The conventional measurement values that are fixed at the last four positions are not treated as measurements that include the Top-K of the entire generated part. Performance after the change has not been measured.

FlashProve has a test position range r:e in the request. For P prompts and R replies, r=P−1, e=P+R−1, and the test target at each position t is the next token t+1. The exact-match policy checks that the target reply token is the largest logit token of the integer model. The clipped-gap policy is a separate permissibility condition, distinguishing it from greedy matching. [Requirements and verification conditions] (https://github.com/anthropics/FlashProve/blob/main/guide/verify-a-proof.md) · [Output head specifications] (https://github.com/anthropics/FlashProve/blob/main/docs/format/11-4-output-head.md)

FlashProve's typical published value of 111.23 prefill tokens/sec is for H100, batches of 24 requests, and 1,024 token prompts, with each request proving the next 1 token. A separate measurement for the entire reply is 524 prompts, 31-500 saved replies, and 1,024 positions, making it 108.67 tokens/second with the clipped-gap policy and 108.73 tokens/second without checking the reply position in the same request. We do not infer Atlas' Top-K additional costs from the latter comparison. In FlashProve, the specification states that even if the range r:e is changed, the output head array length and round order do not change. [Performance condition](https://github.com/anthropics/FlashProve/blob/main/guide/performance.md) · [Evaluation weight that includes range](https://github.com/anthropics/FlashProve/blob/main/docs/format/11-4-output-head.md)

### Explicit checked position range r:e

Unify the CLI specification to the same position range as FlashProve, starting from 0 and not including the end, and use `--check-range R:E`. If there are P prompts and R replies, then P−1:P+R−1. If it is a candidate for the next 1 token for N inputs, specify N-1:N. The previous `--prompt-tokens` has been replaced. The public output of this Atlas API is the Top-8 candidates for each target location, and a separate process is required to check for greedy matches with the actual reply token, like FlashProve's exact-match.

### Static cost of increasing checked positions

If the input length N is fixed and only the number of checked positions R is increased, the forward pass dimensions of layer are the same. Top::select calculates the inner product with the entire vocabulary at each target position, and stores the total R×V sum of products in the i128 raw array. Top::record records the difference between the upper and lower bounds of each logit as two witness columns, and makes them subject to BitZ's commit and opening. The amount of candidates published is R×K, but the cost of proving the comparison depends on the total vocabulary V. rows_per_block=4 divides the target row into up to 4 positions. There are small differences depending on the starting position of the range and the group boundaries.

For a vocabulary of 151,936, the raw array is 9.27 MiB at 4 target positions, 296.75 MiB at 128 positions, 1,187 MiB at 512 positions, and 2,374 MiB at 1,024 positions. This is the capacity based on the exact number of elements in a single raw array, not the peak of the process. The storage area packed with the width of the actual data and the BitZ work area are added to the upper and lower limit difference column. The number of claims before Top-K reduction also increases, and there is an additional cost to create weights for the final normalization. Comparison of time, peak, and proof size of the current version with different checked positions has not been measured.

### Differences from FlashProve output head implementation

Read public commit 9e2bdd8ff5bf9c62f18263d7dac189b0400b260c `prover/head/forward.cuh`, `rows.cuh`, `verifier/src/vf_output_head_check.inc`. HeadForward::forward traverses the vocabulary slice three times to create the maximum value, cost, and margin. Recalculate logit on each scan and do not keep the entire raw logit of R×V. k_head_chosen takes the token to be checked directly from the input tok[t+1] and uses the next token y only at the end position. The output conditions are different from the proof of Atlas' current Top-8 candidate list.

HeadForward::forward's GEMM, kernel grid, and cell array correspond to fixed T. k_head_margins fills the array of all T positions and zeroes out-of-range margin digits and lookup keys. The verifier sets phiC[t] to zero if it is not a target, and reflects the selection range to the public coefficient of Sumcheck. Even if the checked range is expanded with a fixed T, the proof dimensions will remain the same, but the cost of arraying all T positions will be borne from the beginning. Atlas processes up to four target positions and adds comparison witnesses according to the number of target positions, so the small additional cost of FlashProve cannot be obtained by simply changing the range specification. [prover](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/head/forward.cuh#L665-L721) · [row dimension coefficient](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/head/rows.cuh) · [verifier](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/verifier/src/vf_output_head_check.inc#L175-L188)

## Proof of greedy output based on FlashProve

Replace the proof of the Top-8 candidates and directly test the actual next token tokens[t+1] at each position t in the test range. The last position uses the public next token. The comparison score is the final normalized output and the unrounded integer sum of products of the output weights, and the lowest ID is chosen for ties. The old Top-K was the logit ranking after rounding, so the selection conditions will change if there is a tie due to rounding. The generated sequence must match this integer greedy rule.

For each vocabulary v, record D[t,v]=<h[t],W[selected[t]]−W[v]>−[v<selected[t]] as a non-negative BitZ witness. The sum of products is calculated and discarded in sections of up to 32 positions x 16,384 vocabularies, and an i128 array of all positions x all vocabularies is not created. Comparison values for sections are summarized in a common row/vocabulary evaluation point. The public weights are folded in the lexical direction, and the sum of D's evaluation and tie correction for all target positions is reduced to h's evaluation with one degree 3 Sumcheck. Do not add new commits to intermediate hidden states.

This is an implementation using the existing Sumcheck chain and BitZ, and is not a port of FlashProve's CUDA/PCS/clipped-gap policy. The comparison witness is created according to the checked position, and does not use the entire fixed T array of FlashProve. The maximum size of the temporary array for each partition is 8 MiB, but the total storage capacity of the compressed comparison witness depends on the number of target positions times the number of vocabulary. Updated proof format and transcript identifier. The old Top-K proof needs to be regenerated. Performance has not been measured, and the value of about 5 minutes for the last 4 positions of Top 8 in the past is not treated as actual measurement of the new method.

## Output-proof cost by number of greedy selections checked

Measured with code after changing to greedy method on 2026-11-29. The actual model weights of Qwen3-0.6B and the final normalized output of 1,024 positions obtained by forward pass of all 28 layers were fixed. M3 Pro, 18 GiB, Rayon 11 threads, 14-bit fractional part, BitZ 512 rows, FP119. Using Cargo's optimization level 3 test build, I changed the checked position to the last 4, 32, 128, and 512 positions. Median of 3 times for each condition.

This is a measurement of the output head alone. We prepared a strict greedy token for a fixed hidden state at each position and used the same data for all conditions. The generation time includes the creation of a comparison witness, the first commit, greedy's aggregation Sumcheck, BitZ's recommitment/opening, and writing the proof file. The evaluation claim of the returned hidden state was checked against the MLE evaluation of fixed real data. The reverse order proof of the model main implementation and the final normalization proof are not included. The test token sequence created in this procedure is created from a fixed hidden state, and is not a test in which the entire generated sequence is autoregressively generated to verify the model main implementation.

Loading weights, building models, preparing hidden states and greedy tokens are not timed. Peak physical memory is the entire process, including weight reads, not the RAM of the output head alone. Only the comparison witness is packed into the BitZ group, and there is no group mix or parallel execution with the model main implementation.

| Number of test positions | Output proof generation | Verification | Peak physical memory | Output proof size | Witness column | BitZ group |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.365 seconds | 0.113 seconds | 2.977 GiB | 1.258 MiB | 12 | 1 |
| 32 | 1.463 seconds | 0.182 seconds | 2.903 GiB | 8.356 MiB | 12 | 1 |
| 128 | 3.648 seconds | 0.317 seconds | 3.021 GiB | 21.036 MiB | 48 | 3 |
| 512 | 13.612 seconds | 0.957 seconds | 3.304 GiB | 83.549 MiB | 192 | 10 |

| Number of checked positions | Creation of comparison witness | First commit | aggregation | recommitment and opening/writing |
|---:|---:|---:|---:|---:|
| 4 | 0.042 seconds | 0.006 seconds | 0.133 seconds | 0.183 seconds |
| 32 | 0.312 seconds | 0.046 seconds | 0.150 seconds | 0.953 seconds |
| 128 | 1.276 seconds | 0.128 seconds | 0.235 seconds | 2.012 seconds |
| 512 | 5.092 seconds | 0.491 seconds | 0.564 seconds | 7.397 seconds |

From 128 to 512 positions, the number of positions is 4x, the generation time is 3.73x, and the proof size is 3.97x. For large ranges, the time and proof size are approximately proportional to the number of positions. From position 4 to 512, the generation time increases from about 0.365 seconds to 13.612 seconds, and the difference in the output part is about 13.248 seconds. Actual increment to overall time including model main implementation is not measured. Approximately 54% of the 512 positions are recommitment, opening, and writing, and approximately 37% are creating comparison witnesses. The aggregation part is about 4%. After aggregation to a shared Sumcheck, comparison column generation and BitZ became the main increases. Verification was successful on each trial.

The digest for reproduction is below.
- weights SHA-256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`
- input SHA-256 `13588a54268bb503143af05e80c7d8feb2c7a8abb5d93a37ccc1c176a524e67a`
- hidden SHA-256 `2a1e7091f49254f51a43103304081374bce8c0a56eaa32175458fb180b6d55f7`
- selected SHA-256 `31349b2df778f9d4e5b3fb2a98cb470ae793894b1e7391e1bf524ee24f008391`

<details>
<summary>Breakdown of all trials</summary>

```tsv
positions	trial	record_s	commit_s	reduce_s	open_s	prove_s	verify_s	proof_bytes	peak_gib
4	1	0.042432	0.00637	0.133345	0.182512	0.36468	0.114288	1319037.0	2.9982537627220154
4	2	0.042072	0.005815	0.131999	0.17526	0.355164	0.113363	1319037.0	2.9019708037376404
4	3	0.042179	0.005878	0.135462	0.1847	0.368239	0.113035	1319037.0	2.9768303632736206
32	1	0.312198	0.045612	0.150361	1.294839	1.803032	0.185603	8762080.0	2.9020012617111206
32	2	0.31343	0.048573	0.151936	0.94906	1.463023	0.181837	8762080.0	2.941902995109558
32	3	0.311743	0.042052	0.150151	0.953127	1.4571	0.181694	8762080.0	2.902794659137726
128	1	1.276331	0.127826	0.231995	2.069535	3.705708	0.317242	22057400.0	3.021126687526703
128	2	1.270029	0.128091	0.23486	1.978738	3.611744	0.318381	22057400.0	2.9854824542999268
128	3	1.276113	0.121493	0.238134	2.012054	3.647816	0.313902	22057400.0	3.02053165435791
512	1	5.291989	0.468148	0.563063	7.378044	13.701266	0.956878	87607888.0	3.264978289604187
512	2	5.09188	0.490569	0.563924	7.396651	13.543051	1.033749	87607888.0	3.304315447807312
512	3	5.091194	0.49357	0.565873	7.461782	13.612447	0.936431	87607888.0	3.437005877494812
```

</details>

## Empirical estimates by sequence length and checked reply length (2026-11-29)

Qwen3-0.6B, total 28 layers, M3 Pro 18 GiB, Rayon 11 threads, fixed point 14 bit, FP119, PCS 512 rows. Once for each condition. The standard is prompt N−1 tokens and actual greedy reply 1 token. Proof generation of all models and measurements that have been successfully verified are used. Generation time includes writing trace and proof, but does not include model loading, setup, and verification.

| Total tokens N | Baseline seconds B_N | Baseline tokens/s | Extra seconds per reply c_N |
|---:|---:|---:|---:|
| 128 | 39.43 | 3.25 | 0.0288 |
| 256 | 62.81 | 4.08 | 0.0267 |
| 512 | 130.86 | 3.91 | 0.0301 |
| 1024 | 307.91 | 3.33 | 0.0271 |

| N | Trace seconds | Verify seconds | Process peak GiB | proof MiB |
|---:|---:|---:|---:|---:|
| 128 | 4.70 | 3.87 | 3.32 | 181.97 |
| 256 | 6.91 | 6.55 | 3.28 | 382.90 |
| 512 | 11.94 | 12.73 | 3.60 | 833.46 |
| 1024 | 26.97 | 26.89 | 4.38 | 1969.81 |

Let R=N−P, T estimation=B_N+c_N(R−1), and TPS estimation=N/T estimation. Add the time and then convert to TPS. c_N was calculated from the difference between R=4 and R=N/2 when measuring only the output part. The error from the midpoint R=N/8 is shown below. This estimation does not verify the overlap of batch configurations and processing when increasing the number of replies in all models. Do not confuse this with the actual measurement of multiple responses overall. Do not extrapolate outside the range of measured N.

| N | Output part R=4 seconds | R=N/8 seconds | R=N/2 seconds | Actual measurement-estimated intermediate point seconds |
|---:|---:|---:|---:|---:|
| 128 | 0.360108 | 0.940754 | 2.090422 | 0.234583 |
| 256 | 0.352697 | 1.480945 | 3.664329 | 0.380460 |
| 512 | 0.354503 | 2.510161 | 7.943881 | 0.348663 |
| 1024 | 0.388743 | 4.122168 | 14.163747 | 0.371022 |

Measurements of the output part include margin generation, commitment, Sumcheck, and BitZ opening for fixed hidden state. It is not the entire proof of multiple replies generated by autoregression. It is measured in a separate process from the overall proof of the standard.

Save the detailed data and SHA-256 of each reference input below. The rerun script and logs are in local artifact `base-tps`.

<details>
<summary>Measurements and input hashes</summary>

```json
{
  "128": {
    "base": {
      "n": 128.0,
      "prompt": 127.0,
      "reply": 1.0,
      "prove": 39.428754,
      "verify": 3.87211,
      "bytes": 190813791.0,
      "tps": 3.246361779527702,
      "peak_gib": 3.3151668906211853,
      "trace_s": 4.69891,
      "tokens_sha256": "6a73bc44eec9211f621f8a6719123ba361dec5af7600a996fc633a6ac1c4a7d1"
    },
    "reply_slope_s": 0.028838566666666666,
    "head_samples": [
      {
        "rows": 4.0,
        "record": 0.045291,
        "commit": 0.005971,
        "reduce": 0.109818,
        "open": 0.199019,
        "prove": 0.360108,
        "verify": 0.107243,
        "bytes": 1320341.0,
        "slots": 36.0,
        "roots": 1.0
      },
      {
        "rows": 16.0,
        "record": 0.178763,
        "commit": 0.024037,
        "reduce": 0.124943,
        "open": 0.612992,
        "prove": 0.940754,
        "verify": 0.138235,
        "bytes": 4534129.0,
        "slots": 60.0,
        "roots": 1.0
      },
      {
        "rows": 64.0,
        "record": 0.638981,
        "commit": 0.073272,
        "reduce": 0.166918,
        "open": 1.211233,
        "prove": 2.090422,
        "verify": 0.201838,
        "bytes": 11167995.0,
        "slots": 84.0,
        "roots": 2.0
      }
    ],
    "middle_head_residual_s": 0.2345832
  },
  "256": {
    "base": {
      "n": 256.0,
      "prompt": 255.0,
      "reply": 1.0,
      "prove": 62.807207,
      "verify": 6.546716,
      "bytes": 401496659.0,
      "tps": 4.075965358561478,
      "peak_gib": 3.282684028148651,
      "trace_s": 6.914979,
      "tokens_sha256": "35c4db5de994d3ebb24de790b9316a0cd24002f6357e823dda2a26879fefe974"
    },
    "reply_slope_s": 0.026706709677419355,
    "head_samples": [
      {
        "rows": 4.0,
        "record": 0.045226,
        "commit": 0.005991,
        "reduce": 0.113842,
        "open": 0.187627,
        "prove": 0.352697,
        "verify": 0.110208,
        "bytes": 1319573.0,
        "slots": 36.0,
        "roots": 1.0
      },
      {
        "rows": 32.0,
        "record": 0.327826,
        "commit": 0.042038,
        "reduce": 0.144542,
        "open": 0.966524,
        "prove": 1.480945,
        "verify": 0.18104,
        "bytes": 8764126.0,
        "slots": 72.0,
        "roots": 1.0
      },
      {
        "rows": 128.0,
        "record": 1.265548,
        "commit": 0.12687,
        "reduce": 0.231843,
        "open": 2.04005,
        "prove": 3.664329,
        "verify": 0.317136,
        "bytes": 22054007.0,
        "slots": 108.0,
        "roots": 3.0
      }
    ],
    "middle_head_residual_s": 0.380460129032258
  },
  "512": {
    "base": {
      "n": 512.0,
      "prompt": 511.0,
      "reply": 1.0,
      "prove": 130.855238,
      "verify": 12.725193,
      "bytes": 873948674.0,
      "tps": 3.9127207120283556,
      "peak_gib": 3.6005465388298035,
      "trace_s": 11.9365,
      "tokens_sha256": "697bd13d1dbca07839d2b440e71027398720d5b37a55bb26553c576919ffc207"
    },
    "reply_slope_s": 0.030116579365079364,
    "head_samples": [
      {
        "rows": 4.0,
        "record": 0.045446,
        "commit": 0.005737,
        "reduce": 0.120629,
        "open": 0.182675,
        "prove": 0.354503,
        "verify": 0.110851,
        "bytes": 1319637.0,
        "slots": 36.0,
        "roots": 1.0
      },
      {
        "rows": 64.0,
        "record": 0.686263,
        "commit": 0.103931,
        "reduce": 0.190809,
        "open": 1.529141,
        "prove": 2.510161,
        "verify": 0.209445,
        "bytes": 11168668.0,
        "slots": 84.0,
        "roots": 2.0
      },
      {
        "rows": 256.0,
        "record": 2.704585,
        "commit": 0.259153,
        "reduce": 0.35828,
        "open": 4.62184,
        "prove": 7.943881,
        "verify": 0.522238,
        "bytes": 43809083.0,
        "slots": 156.0,
        "roots": 5.0
      }
    ],
    "middle_head_residual_s": 0.34866323809523836
  },
  "1024": {
    "base": {
      "n": 1024.0,
      "prompt": 1023.0,
      "reply": 1.0,
      "prove": 307.905558,
      "verify": 26.893101,
      "bytes": 2065496019.0,
      "tps": 3.325695082126449,
      "peak_gib": 4.379309952259064,
      "trace_s": 26.973875,
      "tokens_sha256": "13588a54268bb503143af05e80c7d8feb2c7a8abb5d93a37ccc1c176a524e67a"
    },
    "reply_slope_s": 0.027116149606299215,
    "head_samples": [
      {
        "rows": 4.0,
        "record": 0.05072,
        "commit": 0.006439,
        "reduce": 0.133543,
        "open": 0.198006,
        "prove": 0.388743,
        "verify": 0.116814,
        "bytes": 1319285.0,
        "slots": 36.0,
        "roots": 1.0
      },
      {
        "rows": 128.0,
        "record": 1.304305,
        "commit": 0.135515,
        "reduce": 0.259154,
        "open": 2.423164,
        "prove": 4.122168,
        "verify": 0.313057,
        "bytes": 22055701.0,
        "slots": 108.0,
        "roots": 3.0
      },
      {
        "rows": 512.0,
        "record": 5.151809,
        "commit": 0.524295,
        "reduce": 0.623349,
        "open": 7.864267,
        "prove": 14.163747,
        "verify": 0.934197,
        "bytes": 87614699.0,
        "slots": 252.0,
        "roots": 10.0
      }
    ],
    "middle_head_residual_s": 0.371022448818898
  }
}
```

</details>

### Additional 2,048-token measurement stopped by resource guards

Measurement was started under the same conditions. Input preparation is a process of calculating 1 greedy reply token from a 2,047 token prompt by repeating the existing 1,024 token string. At about 82 seconds, the swap usage increased by more than 1 GiB compared to when the execution started, so it stopped. The process RSS immediately before stopping was 6,102,464 KiB (approximately 5.82 GiB), and the swap usage after stopping was 1,054.12 MiB. Proof generation and verification have not yet been achieved, and actual measurements of proof time, TPS, and peak memory for 2,048 tokens have not been obtained. This stop alone cannot be used to determine that it is impossible to execute.

`Greedy::next` used in the preparation process calculates the inner product of only the final position and does not create a logits array of all positions. The memory increase during preparation is not attributed to the entire logits array for reply selection. Process RSS and system-wide swap growth are different metrics. No changes were made to the implementation. Logs and measurement scripts were saved in local artifact `base-tps-2048`.

### Fixed input preparation for measurements

Since `forward(..., true)` was used in the process of creating the hidden state of the standard reply and output part measurement, it worked until the witness file for proof, the saving of the layer, and the preceding BitZ commit. Change the preparation of `base-tps` and `base-tps-2048`, call the operation of each layer in `Advice::default()` that does not have a file, and discard the record of that layer after passing the output to the next layer. PCS workers, layer save files, and packed witness files are not created. Temporary arrays and metadata within layer are still generated because a common implementation of operations is used. The proof main implementation `prove_greedy_to` has not been changed.

For the actual Qwen3-0.6B with 2 tokens and 28 layers in total, we successfully tested that the corrected preparation process and the final normalized output of the conventional `forward` matched all elements. Recounting of 2,048 tokens has not been performed. As the existing standard measurements were prepared in a separate process, the past actual measured values of proof time and peak memory will not be changed.

### Static reinspection of memory use in the prover

Compare `54fb6ab65` before rewriting and the current version. Layer Trace file saving, pre-reading of the next layer, Lookup/BitZ processing in units of 4 layers, and proof writing for each group still exist. We do not judge that these have been completely lost. Currently, unnecessary storage of activation output of gated MLP and storage of concatenated output of attention are avoided.

The current first-commit pre-execution and parallel export of layer Trace were added after the rewrite to improve speed. Therefore, the array in layer of forward pass, the previous layer during export, the packed array of BitZ, and the PCS work area overlap. Since it is a trade-off with the speed adopted in the past, we cannot simply remove it and treat it as an improvement. Softmax saturation difference is stored in both packed witness and `Option<Vec<i64>>` for each head. At 2,048 positions, it is approximately 32 MiB per corresponding head, and if there are differences in all 16 heads, 1 layer is approximately 512 MiB. This duplication existed before the rewrite and was also recorded in past unresolved candidates. The actual number of applicable heads has not been counted.

9.16 GiB just before the outage of 2,048 is RSS of `ps`. 4.38 GiB of 1,024 is the peak memory footprint of `time -l`. These two values should not be used as the same indicator for the rate of increase. Even in the past records of 1,024 total 28 layers, there is a difference of peak footprint 3.46 GiB and maximum RSS 6.82 GiB. From this static inspection, we cannot determine the overall breakdown of 9.16 GiB or memory regression. No implementation changes or re-measurements were made to the proof main implementation.

### Removing duplicate storage of Softmax differences

Delete `SoftTrace.excess`. The original copy of the saturated difference is only the existing packed witness, and in reverse order, the data is expanded only to the processing head. Read with an existing loop that expands the lookup index. If the difference width of all tiles is zero, no array is allocated. The temporary array for forward pass head calculation remains, but after the head is finished, the normal difference array is not carried over to layer Trace, nor is it saved in the layer file. Advance commit, parallel write, and reverse order read ahead were maintained.

For each Full/Causal mask, the verification side also succeeded by directly comparing the score claim returned from the restored witness and each evaluation request with the evaluation in a test combining the presence or absence of saturation and 3 non-bipotent positions. `safetensors-weights` 15 valid library tests passed. Time and memory for all models have not been remeasured, and reductions and speed maintenance have not been measured. `src` Rust after the change has 6,150 lines excluding tests, and `build.rs` 19 lines separately.

### Batch remeasurement command for 128 to 2,048 tokens

Run `python3 model-specific-proving/scripts/measure.py` in the terminal. For 128, 256, 512, 1,024, and 2,048 tokens, proof and verify all 28 layers including 1 reply token, and measure the number of replies of 4, N/8, and N/2 in the output part. The screen displays the RSS, CPU, swap, free space, and completion of each process every 15 seconds, and finally the total time, TPS, peak memory footprint, and estimated coefficient of reply addition are tabulated. Specify whether it ended normally or abnormally when it ends. No separate monitoring commands required.

The results are saved in `~/.codex/measurements/model-specific-proving/<run timestamp>/`. `results.json`, `status.json`, save the overall log, each processing log, resource usage time series, and code commits and probes during execution. Add an internal test module only when building, and return to the original source after completion. Ctrl+C will also stop child processes. Resource stoppage was over 13 GiB for RSS, increase in swap was over 4 GiB, free space was less than 3 GiB, and each process took over 60 minutes. Display the reason for suspension. We have only prepared the script and have not yet started re-measurement.

If batch measurement is interrupted, use `python3 model-specific-proving/scripts/measure.py --resume` to restart from the most recent execution with saved inputs and results. Successful conditions and input/output preparation data are inherited, and only uncompleted conditions are executed. The results will be saved in the directory with the new date and time, and the previous logs will not be changed. After the storage was stopped on 2026-11-29, there were 2,048 total proofs/verifications, preparation of the output part, and measurement of 4, 256, and 1,024 responses. The restart script has only been prepared, and measurement has not yet started.

## Remeasuring 128–2,048 tokens after removing duplicate storage

2026-11-29. Qwen3-0.6B total 28 layers, M3 Pro 18 GiB, 11 threads, fixed point 14 bit, FP119, PCS 512 rows. Once for each condition. The entire measurement includes one reply token and includes trace, proof generation, and file writing, and model loading, preparation, and verification are not included in the generation time. Post-generation verification was successful under each condition. 128-1,024 is the result of `20261129-114642`, 2,048 is the result of restarted `20261129-120618`.

| Total number of tokens | proof generation seconds | TPS | verification seconds | peak footprint GiB | proof GiB | estimated reply addition seconds/token |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 36.2888 | 3.5273 | 3.6464 | 3.0748 | 0.1777 | 0.0268 |
| 256 | 60.1674 | 4.2548 | 6.2557 | 3.0908 | 0.3739 | 0.0264 |
| 512 | 124.0643 | 4.1269 | 11.8118 | 3.1628 | 0.8139 | 0.0263 |
| 1024 | 291.6889 | 3.5106 | 25.4643 | 4.0219 | 1.9236 | 0.0258 |
| 2048 | 777.5060 | 2.6341 | 60.8241 | 4.9951 | 5.1030 | 0.0255 |

The reply addition coefficient was calculated from the difference between R=4 and R=N/2 in the output part. This is not the time to prove multiple replies in total. The estimation formula is B_N+c_N(R−1).

In 2,048 actual measurements, the peak memory footprint of the process is 5,363,459,072 bytes (5.00 GiB), and the maximum RSS is 13,071,499,264 bytes (12.17 GiB). Both are different indicators. System swap remained at 216.94 MiB during measurement and did not increase. I actually completed the race on this 18 GiB machine. The free disk space sampling starts at 89.200 GiB and minimum at 60.835 GiB, with a difference of 28.365 GiB. This is not the exact total temporary file capacity because it may include the influence of other processes. The proof file is 5,479,308,371 bytes (approximately 5.10 GiB).

From 1,024 to 2,048, the generation time is 2.67 times and the footprint is 1.24 times. RAM is not increasing at the same rate as time is increasing. The total interval of 2,048 is Trace 60.34 seconds, first commit remaining 23.93 seconds, Attention reverse order 238.77 seconds, MLP reverse order 50.15 seconds, Lookup 180.32 seconds, opening 641.34 seconds. Cannot be combined because there are parallel sections and nested sections. The total time measured by the GKR inside the opening was 570.73 seconds.

Original logs, resource transitions, and all measured values are saved in `~/.codex/measurements/model-specific-proving/20261129-120618/`. The aggregation source is also saved below.

<details>
<summary>Measurements for successful conditions</summary>

```json
[
  {
    "name": "check-preparation",
    "status": "OK",
    "seconds": 10.262599999999999,
    "output": [
      "PREPARATION_MATCH rows=2 layers=28",
      "          3314696192  maximum resident set size",
      "          3159516416  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "prepare-128",
    "status": "OK",
    "seconds": 10.276580458000002,
    "output": [
      "PREPARED n=128 generated=1969 seconds=7.205118",
      "          3222765568  maximum resident set size",
      "          3176571840  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "full-128",
    "status": "OK",
    "seconds": 49.011278875,
    "output": [
      "FULL n=128 prompt=127 reply=1 prove=36.288785 verify=3.646358 bytes=190813791",
      "          5531385856  maximum resident set size",
      "          3301536576  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "prepare-head-128",
    "status": "OK",
    "seconds": 12.32639725,
    "output": [
      "          3305570304  maximum resident set size",
      "          4607304768  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "head-128-4",
    "status": "OK",
    "seconds": 9.257498917000007,
    "output": [
      "RESULT rows=4 record=0.045249 commit=0.006268 reduce=0.108127 open=0.175743 prove=0.335395 verify=0.106251 bytes=1320341 slots=36 roots=1",
      "          3201794048  maximum resident set size",
      "          3155567424  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "head-128-16",
    "status": "OK",
    "seconds": 10.304272416000003,
    "output": [
      "RESULT rows=16 record=0.170151 commit=0.023995 reduce=0.122190 open=0.601296 prove=0.917644 verify=0.134352 bytes=4534129 slots=60 roots=1",
      "          3273359360  maximum resident set size",
      "          3218809920  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "head-128-64",
    "status": "OK",
    "seconds": 11.345923291999995,
    "output": [
      "RESULT rows=64 record=0.632278 commit=0.072267 reduce=0.166488 open=1.073927 prove=1.944973 verify=0.195625 bytes=11167995 slots=84 roots=2",
      "          3577118720  maximum resident set size",
      "          3309740544  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "prepare-256",
    "status": "OK",
    "seconds": 11.301183624999993,
    "output": [
      "PREPARED n=256 generated=13042 seconds=8.151351",
      "          3201794048  maximum resident set size",
      "          3155567424  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "full-256",
    "status": "OK",
    "seconds": 75.50497908399998,
    "output": [
      "FULL n=256 prompt=255 reply=1 prove=60.167373 verify=6.255650 bytes=401496659",
      "          7175536640  maximum resident set size",
      "          3318677440  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "prepare-head-256",
    "status": "OK",
    "seconds": 14.399092333999988,
    "output": [
      "          3376332800  maximum resident set size",
      "          4598572160  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "head-256-4",
    "status": "OK",
    "seconds": 9.243875583000005,
    "output": [
      "RESULT rows=4 record=0.044857 commit=0.006016 reduce=0.112354 open=0.177961 prove=0.341196 verify=0.107471 bytes=1319573 slots=36 roots=1",
      "          3256320000  maximum resident set size",
      "          3210142720  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "head-256-32",
    "status": "OK",
    "seconds": 10.291689292000001,
    "output": [
      "RESULT rows=32 record=0.322862 commit=0.043459 reduce=0.145376 open=0.928307 prove=1.440017 verify=0.171991 bytes=8764126 slots=72 roots=1",
      "          3201794048  maximum resident set size",
      "          3155583872  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "head-256-128",
    "status": "OK",
    "seconds": 12.469582166999999,
    "output": [
      "RESULT rows=128 record=1.253490 commit=0.131551 reduce=0.230586 open=2.004326 prove=3.619965 verify=0.292097 bytes=22054007 slots=108 roots=3",
      "          3891822592  maximum resident set size",
      "          3520177600  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "prepare-512",
    "status": "OK",
    "seconds": 14.386500500000011,
    "output": [
      "PREPARED n=512 generated=34784 seconds=10.631006",
      "          3256320000  maximum resident set size",
      "          3210142720  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "full-512",
    "status": "OK",
    "seconds": 144.38623304200001,
    "output": [
      "FULL n=512 prompt=511 reply=1 prove=124.064318 verify=11.811846 bytes=873948674",
      "         10487414784  maximum resident set size",
      "          3395983680  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "prepare-head-512",
    "status": "OK",
    "seconds": 19.627176916999986,
    "output": [
      "          3549429760  maximum resident set size",
      "          4636386816  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "head-512-4",
    "status": "OK",
    "seconds": 9.287075540999979,
    "output": [
      "RESULT rows=4 record=0.044051 commit=0.005501 reduce=0.120681 open=0.178805 prove=0.349050 verify=0.109494 bytes=1319637 slots=36 roots=1",
      "          3256320000  maximum resident set size",
      "          3210159168  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "head-512-64",
    "status": "OK",
    "seconds": 11.408968375000029,
    "output": [
      "RESULT rows=64 record=0.634513 commit=0.072562 reduce=0.175776 open=1.107314 prove=1.990186 verify=0.198758 bytes=11168668 slots=84 roots=2",
      "          3578413056  maximum resident set size",
      "          3336135872  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "head-512-256",
    "status": "OK",
    "seconds": 16.78765737499998,
    "output": [
      "RESULT rows=256 record=2.500191 commit=0.247260 reduce=0.352923 open=3.881665 prove=6.982057 verify=0.488111 bytes=43809083 slots=156 roots=5",
      "          4404477952  maximum resident set size",
      "          3757025024  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "prepare-1024",
    "status": "OK",
    "seconds": 20.668725542000004,
    "output": [
      "PREPARED n=1024 generated=6529 seconds=16.816876",
      "          3260514304  maximum resident set size",
      "          3214337024  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "full-1024",
    "status": "OK",
    "seconds": 326.03092258400005,
    "output": [
      "FULL n=1024 prompt=1023 reply=1 prove=291.688918 verify=25.464342 bytes=2065496019",
      "         13261651968  maximum resident set size",
      "          4318510784  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "prepare-head-1024",
    "status": "OK",
    "seconds": 31.057870250000065,
    "output": [
      "          3708239872  maximum resident set size",
      "          4573881984  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "head-1024-4",
    "status": "OK",
    "seconds": 9.279840834000083,
    "output": [
      "RESULT rows=4 record=0.044505 commit=0.006087 reduce=0.128097 open=0.185209 prove=0.363920 verify=0.111453 bytes=1319285 slots=36 roots=1",
      "          3277553664  maximum resident set size",
      "          3223004224  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "head-1024-128",
    "status": "OK",
    "seconds": 12.545269334000068,
    "output": [
      "RESULT rows=128 record=1.251786 commit=0.129311 reduce=0.247405 open=1.996308 prove=3.624834 verify=0.297987 bytes=22055701 slots=108 roots=3",
      "          4023140352  maximum resident set size",
      "          3539789248  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "head-1024-512",
    "status": "OK",
    "seconds": 23.345130874999995,
    "output": [
      "RESULT rows=512 record=4.985114 commit=0.491120 reduce=0.604276 open=7.386228 prove=13.466763 verify=0.880807 bytes=87614699 slots=252 roots=10",
      "          4725276672  maximum resident set size",
      "          3603359744  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "prepare-2048",
    "status": "OK",
    "seconds": 43.57165670799998,
    "output": [
      "PREPARED n=2048 generated=6529 seconds=39.667136",
      "          3343859712  maximum resident set size",
      "          3137954752  peak memory footprint"
    ],
    "source_run": "/Users/clankpan/.codex/measurements/model-specific-proving/20261129-114642"
  },
  {
    "name": "build",
    "status": "OK",
    "seconds": 8.293524332999999,
    "output": []
  },
  {
    "name": "full-2048",
    "status": "OK",
    "seconds": 848.2569429590001,
    "output": [
      "FULL n=2048 prompt=2047 reply=1 prove=777.505975 verify=60.824108 bytes=5479308371",
      "         13071499264  maximum resident set size",
      "          5363459072  peak memory footprint"
    ]
  },
  {
    "name": "prepare-head-2048",
    "status": "OK",
    "seconds": 63.30505604099994,
    "output": [
      "          3915874304  maximum resident set size",
      "          4572391552  peak memory footprint"
    ]
  },
  {
    "name": "head-2048-4",
    "status": "OK",
    "seconds": 9.28987379099999,
    "output": [
      "RESULT rows=4 record=0.045108 commit=0.006356 reduce=0.146714 open=0.177945 prove=0.376154 verify=0.117452 bytes=1320404 slots=36 roots=1",
      "          3252125696  maximum resident set size",
      "          3205948416  peak memory footprint"
    ]
  },
  {
    "name": "head-2048-256",
    "status": "OK",
    "seconds": 16.772705166999913,
    "output": [
      "RESULT rows=256 record=2.495129 commit=0.247135 reduce=0.389335 open=3.853863 prove=6.985498 verify=0.497897 bytes=43804314 slots=156 roots=5",
      "          4496080896  maximum resident set size",
      "          3730712384  peak memory footprint"
    ]
  },
  {
    "name": "head-2048-1024",
    "status": "OK",
    "seconds": 37.17042233300003,
    "output": [
      "RESULT rows=1024 record=9.951066 commit=0.975593 reduce=1.098616 open=14.365187 prove=26.390499 verify=1.666524 bytes=175220341 slots=444 roots=20",
      "          5137498112  maximum resident set size",
      "          3598789248  peak memory footprint"
    ]
  }
]
```

</details>

### Peak storage growth during remeasurement

The free space at the start of the overall proof minus the minimum free space during measurement. Observations are made at approximately 1-second intervals, and include both a temporary file and an output proof. It differs from the strict peak exclusive to the proof process because it may include writes by other processes and the influence of the file system. It is not the required capacity of the entire machine, including existing model weights and build artifacts.

| Total number of tokens | Peak storage increase GiB |
|---:|---:|
|128|1.255|
|256|2.574|
|512|5.419|
|1,024|11.949|
|2,048|28.365|

1,024 → 2,048, approximately 2.37 times. This is larger than the rate of increase in the RAM footprint, and requires a storage area equivalent to the amount of RAM saved by saving files. It stopped with 25 GiB free before execution of 2,048, and completed when re-running with 89 GiB free.

### Causes of GKR growth in the repeated measurements

At 1,024 → 2,048, the span number of `Prove GKR` (once per group) is 237 → 626, total 206.89 → 570.73 seconds, average 0.8730 → 0.9117 seconds per time. The number of times increased by 2.64 times, and the average time increased by about 4.4%. Therefore, the current increase in the total GKR time can be explained by the increase in the number of groups rather than the sudden slowdown in processing for one group. However, the shapes of each group are not necessarily the same, so this is not a performance comparison of the same shapes. The total timed PCS opening was 53.26 → 160.16 seconds, and in addition to the same increase, the average was 0.2247 → 0.2559 seconds.

The meaning of the improvement is that reducing not only the GKR kernel but also the number of witness bits passed to GKR, the amount of padding, and the actually necessary range constraints may have a concurrent effect on the overall computation, proof size, and storage capacity. Simply increasing the group upper bound and reducing the number of times does not necessarily reduce the total amount of work, and may also increase RAM. The padding reduction from MLP width 3,072 to 4,096 is an existing unresolved candidate and is not treated as a new discovery. In the past, retention of the first commit was rejected due to an increase in memory of about 0.85 GiB and a total difference of about 1.37 seconds, so we will not re-propose it.

### Extrapolation to 4,096 tokens

Prediction from overall standard measurement including 1 reply token. The generation time and peak storage increase are 2,351.41 seconds (approximately 39.2 minutes) and 74.621 GiB, respectively, by extrapolating the quadratic equation passing through the three points of 512, 1,024, and 2,048 to 4,096. The peak memory footprint is 6.941 GiB by extending the increase from 1,024 to 2,048 in a straight line against the number of tokens. 4,096 have not yet been measured, and the validity of the fit and changes in group shape and execution status have not been verified. Point estimation instead of interval estimation. In the figure, up to 2,048 is distinguished by a solid line, and from 2,048 to 4,096 is distinguished by a broken line.
