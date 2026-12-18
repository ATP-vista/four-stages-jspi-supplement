# Numerical diagnostics

Standardized discrepancies, in units of the corresponding SE. `control` compares virtual and unadjusted scores; `plain` compares 16 unweighted nets with the main nets. `seq_diff` compares predictive to tilted raw-stack simulation.

## M = 100

Q = 3.27324351 (SE 9.17e-06); omitting its cross term gives 2.0000060.
Two-batch net estimate: 8.4343945 (SE 9.078e-05).
Seq predictive: -1.0056208 (0.0009961); tilted stacks: -1.0062078 (0.0007306); ignoring weights: -0.8955417.
P4, probability of four nonempty batches: 0.81748088 (2.14e-05).

|Comparison|Standardized discrepancy|
|:--|--:|
|Q|0.432|
|norm|0.541|
|var|-0.717|
|MC2|2.999|
|stack_Q|0.653|
|stack_norm|1.370|
|seq_diff|0.450|
|control_P3|0.151|
|control_P4|0.759|
|control_C3|-0.057|
|control_C4|1.072|
|control_P3b|-0.264|
|control_P4b|0.738|
|control_MC2|1.739|
|plain_P3|-0.987|
|plain_P4|-0.034|
|plain_C3|-0.978|
|plain_C4|0.207|
|plain_P3b|-0.376|
|plain_P4b|-0.132|
|plain_MC2|-1.536|
|plain_D3|-1.225|

|Policy|Pilot precision|z|c|H (precision)|K or second z|
|:--|--:|--:|--:|--:|--:|
|P3|12|0.92|1.89|32|1.61|
|P4|10|1.16|1.35|32|0.51|
|C3|12|0.91|1.96|31|1.82|
|C4|10|0.98|1.58|31|0.98|
|P3b|12|0.93|1.95|30|1.6|
|P4b|10|1.16|1.36|30|0.52|

## M = 1000

Q = 3.27325694 (SE 1.5e-05); omitting its cross term gives 2.0000149.
Two-batch net estimate: 29.8568985 (SE 0.0005349).
Seq predictive: -1.1740103 (0.001086); tilted stacks: -1.1731906 (0.0007519); ignoring weights: -0.8318894.
P4, probability of four nonempty batches: 0.91613835 (1.29e-05).

|Comparison|Standardized discrepancy|
|:--|--:|
|Q|1.163|
|norm|1.578|
|var|0.467|
|MC2|-1.009|
|stack_Q|0.815|
|stack_norm|-0.447|
|seq_diff|-0.604|
|control_P3|1.272|
|control_P4|-0.518|
|control_C3|1.254|
|control_C4|0.080|
|control_P3b|1.291|
|control_P4b|-0.505|
|control_MC2|-1.163|
|plain_P3|-0.445|
|plain_P4|-0.412|
|plain_C3|0.094|
|plain_C4|0.011|
|plain_P3b|-0.400|
|plain_P4b|-0.354|
|plain_MC2|-2.129|
|plain_D3|-0.309|

|Policy|Pilot precision|z|c|H (precision)|K or second z|
|:--|--:|--:|--:|--:|--:|
|P3|44|1.47|2.14|248|2.17|
|P4|33|1.82|1.94|235|0.88|
|C3|44|1.38|2.01|247|2.76|
|C4|34|1.62|2.11|231|1.62|
|P3b|44|1.48|2.15|236|2.18|
|P4b|33|1.82|1.9|226|0.88|

## M = 10000

Q = 3.27322702 (SE 1.24e-05); omitting its cross term gives 1.9999876.
Two-batch net estimate: 83.9492469 (SE 0.001671).
Seq predictive: -1.2371226 (0.001525); tilted stacks: -1.2354797 (0.0006212); ignoring weights: -0.7182358.
P4, probability of four nonempty batches: 0.95942958 (4.17e-06).

|Comparison|Standardized discrepancy|
|:--|--:|
|Q|-1.011|
|norm|0.654|
|var|0.415|
|MC2|-1.525|
|stack_Q|-0.082|
|stack_norm|-0.492|
|seq_diff|-0.996|
|control_P3|-0.509|
|control_P4|-0.035|
|control_C3|-0.501|
|control_C4|0.859|
|control_P3b|-0.506|
|control_P4b|-0.146|
|control_MC2|-1.151|
|plain_P3|-1.417|
|plain_P4|0.973|
|plain_C3|-1.578|
|plain_C4|0.951|
|plain_P3b|-1.510|
|plain_P4b|0.864|
|plain_MC2|0.223|
|plain_D3|-1.444|

|Policy|Pilot precision|z|c|H (precision)|K or second z|
|:--|--:|--:|--:|--:|--:|
|P3|152|2.04|2.55|1866|2.68|
|P4|100|2.44|2.48|1668|1.3|
|C3|153|1.71|2.2|1935|3.42|
|C4|104|2.22|2.55|1681|2.22|
|P3b|152|2.04|2.51|1813|2.72|
|P4b|98|2.41|2.47|1566|1.33|

## M = 100000

Q = 3.27321687 (SE 1.99e-05); omitting its cross term gives 1.9999843.
Two-batch net estimate: 216.6721034 (SE 0.007462).
Seq predictive: -1.2545698 (0.002754); tilted stacks: -1.2593404 (0.0005457); ignoring weights: -0.5976940.
P4, probability of four nonempty batches: 0.98001611 (1.54e-06).

|Comparison|Standardized discrepancy|
|:--|--:|
|Q|-1.139|
|norm|-1.044|
|var|-1.539|
|MC2|1.012|
|stack_Q|0.707|
|stack_norm|-0.476|
|seq_diff|1.705|
|control_P3|0.418|
|control_P4|0.416|
|control_C3|0.493|
|control_C4|-0.359|
|control_P3b|0.365|
|control_P4b|1.042|
|control_MC2|0.511|
|plain_P3|1.436|
|plain_P4|0.577|
|plain_C3|0.586|
|plain_C4|0.301|
|plain_P3b|-0.009|
|plain_P4b|0.784|
|plain_MC2|-1.351|
|plain_D3|0.729|

|Policy|Pilot precision|z|c|H (precision)|K or second z|
|:--|--:|--:|--:|--:|--:|
|P3|446|2.56|2.99|12340|3.09|
|P4|290|2.97|3.01|10983|1.82|
|C3|556|2.01|5.23|11190|4.02|
|C4|265|2.76|2.97|11038|2.76|
|P3b|498|2.58|2.97|12951|3.18|
|P4b|279|2.91|2.95|11025|1.84|

## M = 1000000

Q = 3.27325604 (SE 2.67e-05); omitting its cross term gives 2.0000053.
Two-batch net estimate: 535.6484331 (SE 0.01909).
Seq predictive: -1.2690013 (0.001031); tilted stacks: -1.2681957 (0.0004224); ignoring weights: -0.4901998.
P4, probability of four nonempty batches: 0.99087598 (4.05e-07).

|Comparison|Standardized discrepancy|
|:--|--:|
|Q|0.618|
|norm|-0.664|
|var|-0.116|
|MC2|-2.147|
|stack_Q|0.892|
|stack_norm|0.984|
|seq_diff|-0.710|
|control_P3|-1.375|
|control_P4|1.620|
|control_C3|-1.224|
|control_C4|-0.394|
|control_P3b|-1.134|
|control_P4b|1.205|
|control_MC2|0.310|
|plain_P3|1.896|
|plain_P4|-1.128|
|plain_C3|2.230|
|plain_C4|-2.168|
|plain_P3b|2.304|
|plain_P4b|-1.340|
|plain_MC2|1.082|
|plain_D3|2.178|

|Policy|Pilot precision|z|c|H (precision)|K or second z|
|:--|--:|--:|--:|--:|--:|
|P3|1582|3.04|3.33|93267|3.55|
|P4|845|3.45|3.48|75909|2.38|
|C3|2055|2.2|5.26|84068|4.4|
|C4|925|3.32|3.46|74851|3.32|
|P3b|1540|3.07|3.35|89341|3.62|
|P4b|837|3.35|3.36|60939|2.34|

