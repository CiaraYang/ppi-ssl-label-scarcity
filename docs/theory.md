# When does snapshot variance reduction pay off?

## The two update directions

Fix the current student parameters \(\theta\), the saved student parameters \(s\), and the realized reference gradient \(a\). Write \(g_B(\theta)\) for the true-label gradient averaged over a visible minibatch \(B\) of size \(n=256\). Write \(h_C(w)\) for the soft-target gradient with respect to the student parameters \(w\), averaged over a set \(C\). The teacher is frozen. Let \(A\) be a pool minibatch and \(B'\subset B\) the visible samples used for the snapshot correction. At a fixed step the teacher coefficient \(\beta\) is fixed.

\[
\begin{aligned}
D_{\mathrm{PPI}} &= g_B(\theta)+\beta[h_A(\theta)-h_B(\theta)],\\
D_{\mathrm{snap}} &= g_B(\theta)+\beta[a-h_{B'}(s)].
\end{aligned}
\]

The original small snapshot uses \(B'=B\). The lightweight snapshot uses the first \(m=160\) entries of the shuffled visible batch. Both compute the supervised gradient over all 256 entries. The reference \(a\) is a teacher gradient averaged across 1,500 pool images for the original snapshot or 1,050 images for the lightweight snapshot.

## Proposition 1. Snapshot noise reduction and subsampling

Consider fresh diagnostic draws of \(A\) and \(B\) at the same fixed student state, with \(A\) drawn independently of \(B\). Let \(V(\cdot)=\mathrm{tr}\,\mathrm{Cov}(\cdot)\) and \(C_w=\mathrm{tr}\,\mathrm{Cov}(g_B(\theta),h_B(w))\). Treat \(a\) as fixed within a refresh interval. If \(B'\) is a uniform size-\(m\) subset of \(B\), then

\[
\mathbb E[h_{B'}(s)\mid B]=h_B(s).
\]

The full and subsampled snapshot estimators therefore have the same conditional mean for fixed \(s,a\). Since \(g_B(\theta)\) is fixed given \(B\), their covariance with the true-label gradient is also the same. Applying total covariance gives

\[
V(D_{\mathrm{snap},m}) =
V(D_{\mathrm{snap},n})+\beta^2\,\mathbb E[V(h_{B'}(s)\mid B)].
\]

For a fixed batch, the conditional variance trace is \((1/m-1/n)\mathrm{tr}(S_B)\), where \(S_B\) is the sample covariance of the \(n\) per-example snapshot gradients with denominator \(n-1\). Expanding the variances and using independence of the pool minibatch gives

\[
V(D_{\mathrm{PPI}})-V(D_{\mathrm{snap},m})=
\beta^2\left[V(h_A(\theta))+V(h_B(\theta))-V(h_B(s))\right]
-2\beta(C_\theta-C_s)
-\beta^2\mathbb E[V(h_{B'}(s)\mid B)].
\]

Immediately after refresh with \(s=\theta\) and \(m=n\), the variance savings are exactly \(\beta^2 V(h_A(\theta))\) conditional on the anchor. With an older snapshot or smaller correction batch, the same expression gives a criterion for a variance advantage. It includes alignment with the current true-label gradient and the variance cost of subsampling. The result concerns raw directions before Adam updates its moments.

## Proposition 2. The center of the update under MNAR

Let \(H_P(w)\) be the exact average auxiliary gradient over the training pool and \(H_L(w)\) its exact average over the visible training images. For the fresh diagnostic draws above,

\[
\mathbb E[D_{\mathrm{snap}}-D_{\mathrm{PPI}}]
=\beta\{[H_P(s)-H_L(s)]-[H_P(\theta)-H_L(\theta)]+a-H_P(s)\}.
\]

This follows by taking expectations of the two directions and adding and subtracting \(H_P(s)\). The mean-direction shift comprises change in the pool-visible gradient gap and finite-reference error. Under class-dependent MNAR the pool-visible gap can depend on the student state. Anchor variance across refreshes is distinct from the current-step variance conditional on an anchor. Lower conditional variance can occur alongside a change in the mean direction.

## Budget and connection to results

The sample-gradient count at step \(t\) is \(512t\) for PPI-only or soft distillation. PPI-only combines the true-label and auxiliary terms on \(B\) in one backward pass and computes the pool term on \(A\) at the same parameters. For a snapshot with correction size \(m\) and reference size \(k\), it is

\[
(256+m)t+k\lceil t/11\rceil.
\]

The counts agree exactly for the lightweight snapshot and the baselines at 350 updates (179,200). At 400 updates the counts are 205,250 and 204,800. The original snapshot uses 227,200 at 350 and 260,300 at 400. A whole-step baseline can use any count up to the snapshot's actual total. See Figure 3 and Tables 1–2.

The derivation identifies how gradient noise, the anchor and work can change as training proceeds. The checkpoint at which the net effect matters for test accuracy remains an empirical question. Our original variant had an equal-update advantage at every tested checkpoint from 150 to 500. The lightweight 400-step checkpoint showed a positive accuracy gap under a shared cap in the exploratory sweep.

A time-varying test of the proposed mechanism would freeze common student states throughout training, resample the same labeled and pool batches for all arms, and estimate \(C_\theta-C_s\), the conditional direction variance and \(a-H_P(s)\). The archived fixed-step gradient diagnostics address IPW or class-prior weighting and do not supply this time series.

The snapshot equation follows the project reference *PPI-SVRG: Unifying Prediction-Powered Inference and Variance Reduction for Semi-Supervised Optimization*. [Paper](https://arxiv.org/abs/2601.21470)
