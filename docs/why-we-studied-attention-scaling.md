# Why we studied attention scaling

A transformer trained on short sequences could give a lone target token a high attention score and still classify the sequence as having no target. As the number of competing tokens grows, how large a score advantage does the target need to retain its share of attention
?

## Why did the transformer miss a lone target?

As a baseline, we tested whether a detector trained on short inputs could find a lone target in a longer sequence without using attention. The detector applied the same feedforward network to each token independently, took the maximum value of each feature across positions, and used a linear classifier to predict whether the target was present. At every length tested, it correctly classified all sequences with a single target and all sequences with no target. This gave us a control for interpreting the transformer experiments.

We then trained a single-layer, single-head transformer with max pooling on sequences of length 10. At length 1,000, it correctly classified only 43.2% of sequences containing one target. At that same length, accuracy was 100% on sequences with three targets and 100% on sequences with no target. To understand why a lone target was easy to miss, we traced its signal from the attention scores to the classifier.

On controlled inputs containing one target, the target key's mean score **before softmax** rose slightly, from 5.33 at length 10 to 5.74 at length 1,100. Yet its mean **share of attention after softmax** fell from 0.881 to 0.293 as more non-target keys competed for attention. Over the same comparison, the classifier logit fell from 9.35 to −0.61, crossing the decision boundary at zero. Max pooling also selected features from non-target positions that pushed the logit downward. The final prediction reflected both attention dilution and the way the classifier pooled evidence across positions.

## Could the transformer detect a target at longer lengths?

We first kept the transformer architecture fixed and trained on input lengths 10, 20, 50 and 100. The model could now detect a single target at length 8,000, where its mean logit on single-target inputs was 0.39. At length 10,000, that mean fell to −0.58. The model missed every single-target example at that length and correctly classified every three-target example. Training across lengths extended the range of reliable detection, but a lone target could still lose enough influence to reverse the prediction.

We then made the attention scores depend explicitly on sequence length. Of the two variants trained across lengths, the one that multiplied all scores by a learned length-dependent factor missed a lone target at length 10,000. The variant that added a length-dependent bias to target-like keys detected it. Even in that successful run, the target's mean share of attention was 0.910 at length 10 and 0.374 at length 10,000. The prediction at 10,000 told us that enough signal remained at that length. What would determine whether it remained sufficient as the sequence grew further?

## Isolating attention dilution with a single query

My professor suggested reducing the model to a single query and a single non-target token type. We built a trainable detector in which the classifier reads the output of the final-position query directly. This removes the max-pooling step. On a sequence of length $n$ containing one target, the query assigns score $a$ to the target and the same score $b$ to each of the $n-1$ non-targets. With score margin $\Delta=a-b$ and multiplier $\alpha(n)$, we can write the target's share of attention exactly.

```math
p_t(n)=\frac{e^{\alpha(n)\Delta}}{e^{\alpha(n)\Delta}+n-1}.
```

At a constant multiplier, the target's relative weight stays fixed while the competing term grows with every added token. We could now ask how quickly the multiplier had to grow and test the answer by training the same detector with constant, fixed logarithmic and learned logarithmic scaling. For learned logarithmic scaling with coefficient $c$, the expression predicts that target attention approaches one as length grows when $c\Delta>1$. We could measure both factors in the trained detector and check that prediction against its behavior. The single query and identical non-target keys make that test exact. Of the effects we observed in the earlier transformer, attention dilution is the one the final report isolates and explains.
