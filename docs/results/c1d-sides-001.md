# C1d: E5's profit is its long leg; the short leg adds risk and loses at taker

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round C1d" (information, written before it
ran; owner request 2026-12-08).
Status: FINAL.
Failure reading: not applicable (an audit of the adopted book, not a trained arm)

Run: `readers/c1d_sides.py` on Y365's four seeds (`modular-rolling-y365-001`, `y365b-001`, stride 1), on Colab at low
priority beside R1 → `logs_roundr1/c1d.txt`. Day P&L is on ens_books' scale (the day sum of the trades), as in
`c1b-concentration-001.md`. Calmar = mean x 365 / max drawdown of the pooled day curve.

## 1. The two legs (maker 0.0004 round trip)
| leg | move | %/day [90 % CI] | folds > 0 | Calmar | gross / trade | trades | hit |
|---|---|---|---|---|---|---|---|
| both (E5) | rel | +1.324 [+0.492, +2.171] | 7/7 | 1.77 | +0.191 % | 12927 | 0.52 |
| long | rel | **+1.216 [+0.530, +1.936]** | 7/7 | **2.10** | +0.291 % | 7139 | 0.49 |
| short | rel | +0.130 [-0.277, +0.526] | 4/7 | 0.17 | +0.067 % | 5788 | 0.55 |
| both | abs | +1.471 [+0.738, +2.237] | 6/7 | 1.43 | +0.225 % | 12927 | 0.49 |
| long | abs | +1.393 [+0.649, +2.185] | 6/7 | 1.03 | +0.380 % | 7139 | 0.49 |
| short | abs | +0.096 [-0.799, +1.019] | 4/7 | 0.09 | +0.035 % | 5788 | 0.50 |

Short rel by fold: +0.38 +0.41 +0.85 +0.20 -0.16 -0.64 -0.22. Its last three folds (2025-2026) are negative.

At taker (0.0016):
- the long leg rel is +0.409 % [-0.282, +1.125], 5/7;
- the short leg is -0.566 % [-0.977, -0.169], 1/7;
- E5 as a whole is -0.082 %, 1/7.

## 2. The market's move on the trades
The sign of the trade times the timestamp mean, per trade:
- long +0.089 %;
- short -0.033 %.

E5's longs are taken when the basket also rises, and its shorts are taken against a rising basket. The rel grading
(the trade hedged with the equal-weight basket) removes that beta. The abs long leg's larger gross (+0.380 %)
carries the market's drift, with a Calmar of only 1.03.

## 3. How far single coins move the centre
- |mean - median| of the 5-bar moves per timestamp: median 0.241 %, p90 0.818 %. That is about as large as E5's
  gross per trade (+0.191 %), so the choice of centre is not a detail.
- Only 1.5 % of timestamps have one coin pulling the mean by more than the median absolute move. Single-coin
  outliers are rare. The gap is a skew of the whole cross-section: the mean sits above the median, because crypto
  5-bar moves are right-skewed.
- E5 graded on other centres (evaluation only, not retrained):

  | centre | %/day | Calmar |
  |---|---|---|
  | mean (today) | +1.324 | 1.77 |
  | leave-one-out mean | +1.406 | 1.80 |
  | median | +1.756 | 2.53 |

  The median-graded number is not a tradable P&L: nobody can hold "the median coin" as a hedge ahead of time. It
  only shows that E5's longs beat the typical coin by more than they beat the skew-inflated mean.

## Reading
- **One named cause:** E5's edge is the long side of the momentum tail. The short leg trades the other tail, where
  the move is smaller and has turned against the model since 2025.
- Combined with C1c (57 % of argmax signals long), the long lean is learned, not an accident of the book.
- That points R1 (the relative payoff, now training) in the right direction for the shorts. A long-only E5 is
  already better on Calmar (2.10 against 1.77), but that number is hindsight from this audit.

## Next hypotheses (not pre-registered yet)
1. **E5-long:** the long leg alone, hedged with the basket, pre-registered on a model trained after this reading
   (R1 or the next arm), so the choice of leg is not judged on the data that suggested it.
   - It must be judged in the netted account (17i), with the basket hedge's own cost.
2. **A robust relative label for the decision head (owner question):** centre with the timestamp median instead of
   the mean, and clip the centred move at k x the cross-sectional MAD.
   - The median removes the skew that the right tail puts on every other coin's label.
   - The clip bounds any one coin's pull on the loss.
   - This changes `objectives._payoff` (`relative: "median"`, `clip_mad: k`) and is one arm against R1.
