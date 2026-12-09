package neo.landscape.theory.apps.pseudoboolean.px;

import neo.landscape.theory.apps.pseudoboolean.PBSolution;
import neo.landscape.theory.apps.pseudoboolean.hillclimbers.NoImprovingMoveException;
import neo.landscape.theory.apps.pseudoboolean.hillclimbers.RBallEfficientHillClimber;
import neo.landscape.theory.apps.pseudoboolean.hillclimbers.RBallEfficientHillClimberForInstanceOf;
import neo.landscape.theory.apps.pseudoboolean.hillclimbers.RBallEfficientHillClimberSnapshot;
import neo.landscape.theory.apps.pseudoboolean.problems.EmbeddedLandscape;
import neo.landscape.theory.apps.pseudoboolean.problems.MultiObjectiveLandscape;
import neo.landscape.theory.apps.pseudoboolean.problems.NKLandscapes;
import neo.landscape.theory.apps.pseudoboolean.util.NonDominatedSet;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Properties;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * Exhaustive 2^q oracle verification of {@link TransitionQPartitionCrossover} (MOPX).
 *
 * <p>
 * Compares MOPX's O(q log q) critical-transition sweep against brute-force enumeration
 * of all 2^q component combinations in bi-objective (M=2) NK-landscapes:
 * <ul>
 *   <li>Verifies exact upper bound: supported sweep ND count &le; q + 1 - v &le; q + 1.</li>
 *   <li>Verifies 100% recall of all strict extreme vertices of the 2^q upper-right convex hull.</li>
 *   <li>Measures how often total non-dominated offspring (supported + unsupported) exceed q + 1.</li>
 * </ul>
 * </p>
 */
public class ParetoConvexHullVerificationTest {

    private static final double EPS = 1e-7;

    private static NKLandscapes createNK(int n, int k, long seed) {
        NKLandscapes pbf = new NKLandscapes();
        Properties prop = new Properties();
        prop.setProperty(NKLandscapes.N_STRING, "" + n);
        prop.setProperty(NKLandscapes.K_STRING, "" + k);
        prop.setProperty(NKLandscapes.CIRCULAR_STRING, "random");
        pbf.setConfiguration(prop);
        pbf.setSeed(seed);
        return pbf;
    }

    private static MultiObjectiveLandscape createBiObjective(int n, int k, long seed) {
        EmbeddedLandscape[] lands = new EmbeddedLandscape[]{
                createNK(n, k, seed),
                createNK(n, k, seed + 9999L)
        };
        MultiObjectiveLandscape mo = new MultiObjectiveLandscape(lands);
        mo.setWeights(new double[]{0.5, 0.5});
        return mo;
    }

    private static List<double[]> extractExactNonDominated2D(List<double[]> points) {
        List<double[]> nd = new ArrayList<>();
        for (double[] p : points) {
            boolean dominatedOrDup = false;
            for (int i = nd.size() - 1; i >= 0; i--) {
                double[] q = nd.get(i);
                double d0 = p[0] - q[0];
                double d1 = p[1] - q[1];
                boolean same = Math.abs(d0) <= EPS && Math.abs(d1) <= EPS;
                boolean qBetter = d0 < -EPS || d1 < -EPS;
                boolean pBetter = d0 > EPS || d1 > EPS;
                if (same || (qBetter && !pBetter)) {
                    dominatedOrDup = true;
                    break;
                } else if (pBetter && !qBetter) {
                    nd.remove(i);
                }
            }
            if (!dominatedOrDup) {
                nd.add(p);
            }
        }
        nd.sort((a, b) -> Double.compare(a[0], b[0]));
        return nd;
    }

    /**
     * Computes strict upper-right convex hull extreme vertices from a sorted 2D non-dominated list.
     * Points must already be sorted in ascending order of f1 (and thus descending f2).
     */
    private static List<double[]> extractStrictUpperConvexHull(List<double[]> sortedNd) {
        List<double[]> hull = new ArrayList<>(sortedNd.size());
        for (double[] p : sortedNd) {
            while (hull.size() >= 2) {
                double[] a = hull.get(hull.size() - 2);
                double[] b = hull.get(hull.size() - 1);
                // Cross product (b - a) x (p - a) for ascending f1, descending f2:
                // Strict concave corner requires cross < 0. If cross >= 0 (collinear or below chord), pop b.
                double cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
                if (cross >= -EPS) {
                    hull.remove(hull.size() - 1);
                } else {
                    break;
                }
            }
            hull.add(p);
        }
        return hull;
    }

    private static boolean containsPoint(List<double[]> list, double[] target) {
        for (double[] p : list) {
            if (Math.abs(p[0] - target[0]) <= 1e-5 && Math.abs(p[1] - target[1]) <= 1e-5) {
                return true;
            }
        }
        return false;
    }

    private static void hillClimb(RBallEfficientHillClimberSnapshot snap, int maxClimbs) {
        int climbs = 0;
        try {
            do {
                snap.move();
                climbs++;
            } while (climbs < maxClimbs);
        } catch (NoImprovingMoveException ignored) {
        }
    }

    /**
     * Verifies Darrell Whitley's Dec 6 (q=4) and Dec 8 (q=5) analytical constructions:
     * - Dec 6: flipping signs of F2 coefficients rotates the lattice and reduces hull vertices as q + 1 - v.
     * - Dec 8: q=5 example has 6 supported extreme points (<= q+1) and 4 unsupported ND points (10 total ND).
     */
    @Test
    public void testDarrellDec6AndDec8Examples() {
        // Dec 6 example: F1(0000)=90, F2(0000)=78, A=[-2,-4,-8,-10]
        double[] A4 = {-2, -4, -8, -10};
        double[][] a4Variants = {
                {11, 9, 7, 5},
                {11, 9, 7, -5},
                {11, 9, -7, -5},
                {11, -9, -7, -5},
                {-11, -9, -7, -5}
        };
        int[] expectedHullSizes = {5, 4, 3, 2, 1};

        for (int idx = 0; idx < a4Variants.length; idx++) {
            double[] a = a4Variants[idx];
            List<double[]> all16 = new ArrayList<>(16);
            for (int mask = 0; mask < 16; mask++) {
                double f1 = 90.0;
                double f2 = 78.0;
                for (int c = 0; c < 4; c++) {
                    if (((mask >> c) & 1) != 0) {
                        f1 += A4[c];
                        f2 += a[c];
                    }
                }
                all16.add(new double[]{f1, f2});
            }
            List<double[]> nd = extractExactNonDominated2D(all16);
            List<double[]> hull = extractStrictUpperConvexHull(nd);
            assertThat(hull.size()).isEqualTo(expectedHullSizes[idx]);
        }

        // Dec 8 example: F1(x) = 50 - x1 - 3x2 - 5x3 - 7x4 - 9x5, F2a(x) = 28 + 8x1 + 3x2 + 4x3 + 6x4 + 2x5
        double[] A5 = {-1, -3, -5, -7, -9};
        double[] a5 = {8, 3, 4, 6, 2};
        List<double[]> all32 = new ArrayList<>(32);
        for (int mask = 0; mask < 32; mask++) {
            double f1 = 50.0;
            double f2 = 28.0;
            for (int c = 0; c < 5; c++) {
                if (((mask >> c) & 1) != 0) {
                    f1 += A5[c];
                    f2 += a5[c];
                }
            }
            all32.add(new double[]{f1, f2});
        }
        List<double[]> nd32 = extractExactNonDominated2D(all32);
        List<double[]> hull32 = extractStrictUpperConvexHull(nd32);
        assertThat(hull32.size()).isEqualTo(6); // <= q+1
        assertThat(nd32.size()).isEqualTo(10);  // 6 supported + 4 unsupported ND
    }

    /**
     * Runs exhaustive 2^q oracle comparison against MOPX across real NK-landscape crossovers.
     */
    @Test
    public void testExhaustive2qVsMopxOnNKLandscapes() {
        VerificationSummary summaryN100 = runVerificationSuite(100, 2, 120, 0.25, 16);
        assertThat(summaryN100.verifiedCrossovers).isGreaterThan(50);
        assertThat(summaryN100.boundQPlus1MinusVViolations).isZero();
        assertThat(summaryN100.boundQPlus1Violations).isZero();
        assertThat(summaryN100.missedHullVertices).isZero();

        VerificationSummary summaryN1000 = runVerificationSuite(1000, 2, 80, 0.05, 16);
        assertThat(summaryN1000.verifiedCrossovers).isGreaterThan(20);
        assertThat(summaryN1000.boundQPlus1MinusVViolations).isZero();
        assertThat(summaryN1000.boundQPlus1Violations).isZero();
        assertThat(summaryN1000.missedHullVertices).isZero();
    }

    private static class VerificationSummary {
        int totalAttempts = 0;
        int skippedLargeQ = 0;
        int verifiedCrossovers = 0;
        int maxQSeen = 0;
        int maxBoundSeen = 0;
        int maxSweepND = 0;
        int maxHullVertices = 0;
        int maxTotal2qND = 0;
        int total2qNDExceedsQPlus1 = 0;
        int boundQPlus1MinusVViolations = 0;
        int boundQPlus1Violations = 0;
        int missedHullVertices = 0;
        long sumQ = 0;
        long sumV = 0;
        long sumSweepND = 0;
        long sumHullVertices = 0;
        long sumTotal2qND = 0;
    }

    private static VerificationSummary runVerificationSuite(int n, int k, int targetPairs, double perturbFactor, int maxExhaustiveQ) {
        MultiObjectiveLandscape mo = createBiObjective(n, k, 2027L + n);
        double[] weights = {0.5, 0.4, 0.3, 0.2, 0.1, 0.6, 0.7, 0.8, 0.9};

        NonDominatedSet archive = new NonDominatedSet(n);
        TransitionQPartitionCrossover mopx = new TransitionQPartitionCrossover(mo);
        mopx.setArchive(archive);
        mopx.setDelta(0.0);
        mopx.setStatsEnabled(true);
        mopx.setSeed(42L);

        Properties rballConfig = new Properties();
        rballConfig.setProperty(RBallEfficientHillClimber.RANDOM_MOVES, "yes");
        rballConfig.setProperty(RBallEfficientHillClimber.R_STRING, "1");
        rballConfig.setProperty(RBallEfficientHillClimber.SEED, "42");

        VerificationSummary summary = new VerificationSummary();
        int perturbMoves = Math.max(2, (int) (perturbFactor * n));

        for (int idx = 0; idx < weights.length; idx++) {
            double w1 = weights[idx];
            mo.setWeights(new double[]{w1, 1.0 - w1});
            RBallEfficientHillClimberForInstanceOf rballfio =
                    (RBallEfficientHillClimberForInstanceOf) new RBallEfficientHillClimber(rballConfig).initialize(mo);

            RBallEfficientHillClimberSnapshot prev = rballfio.initialize(mo.getRandomSolution());
            hillClimb(prev, n);

            int pairsPerWeight = Math.max(5, targetPairs / weights.length);
            for (int p = 0; p < pairsPerWeight; p++) {
                RBallEfficientHillClimberSnapshot curr = rballfio.initialize(new PBSolution(prev.getSolution()), prev);
                curr.softRestart(perturbMoves);
                hillClimb(curr, n);

                summary.totalAttempts++;
                PBSolution childSol = mopx.recombineInternal(prev.getSolution(), curr.getSolution());
                int q = mopx.getNumberOfComponents();

                if (q >= 1 && q <= maxExhaustiveQ) {
                    int v = mopx.getLastUnanimousCount();
                    int bound = q + 1 - v;
                    int exactSweepND = mopx.getLastExactSweepND();

                    double[] bestRaw = mopx.getBestRawObjs();
                    double[] deltaFlat = mopx.getDeltaRawObjsFlat();
                    boolean[] pickedBlue = mopx.getPickedBlue();

                    int numCombinations = 1 << q;
                    List<double[]> all2q = new ArrayList<>(numCombinations);
                    for (int mask = 0; mask < numCombinations; mask++) {
                        double f1 = bestRaw[0];
                        double f2 = bestRaw[1];
                        for (int c = 0; c < q; c++) {
                            if (((mask >> c) & 1) != 0) {
                                double flipSign = pickedBlue[c] ? -1.0 : 1.0;
                                f1 += flipSign * deltaFlat[c * 2];
                                f2 += flipSign * deltaFlat[c * 2 + 1];
                            }
                        }
                        all2q.add(new double[]{f1, f2});
                    }

                    List<double[]> totalNd2q = extractExactNonDominated2D(all2q);
                    List<double[]> trueHull = extractStrictUpperConvexHull(totalNd2q);
                    List<double[]> mopxSweepNd = extractExactNonDominated2D(mopx.getDiagSweepPoints());

                    for (double[] hullPt : trueHull) {
                        if (!containsPoint(mopxSweepNd, hullPt)) {
                            if (summary.missedHullVertices < 3) {
                                System.out.printf(Locale.US, "DEBUG MISSED HULL (N=%d, w1=%.2f, q=%d, v=%d, sweepND=%d, hull=%d): missed=(%.6f, %.6f)%n",
                                        n, w1, q, v, mopxSweepNd.size(), trueHull.size(), hullPt[0], hullPt[1]);
                                System.out.print("  Deltas (df1, df2, d0, pickedBlue): ");
                                for (int c = 0; c < q; c++) {
                                    System.out.printf(Locale.US, "[%.4f, %.4f, pB=%s] ",
                                            deltaFlat[c * 2], deltaFlat[c * 2 + 1], pickedBlue[c]);
                                }
                                System.out.println();
                                System.out.print("  MOPX Sweep ND: ");
                                for (double[] sp : mopxSweepNd) System.out.printf(Locale.US, "(%.4f, %.4f) ", sp[0], sp[1]);
                                System.out.println();
                                System.out.print("  True Hull:     ");
                                for (double[] hp : trueHull) System.out.printf(Locale.US, "(%.4f, %.4f) ", hp[0], hp[1]);
                                System.out.println();
                            }
                            summary.missedHullVertices++;
                        }
                    }

                    if (exactSweepND > bound) {
                        summary.boundQPlus1MinusVViolations++;
                    }
                    if (exactSweepND > q + 1) {
                        summary.boundQPlus1Violations++;
                    }
                    if (totalNd2q.size() > q + 1) {
                        summary.total2qNDExceedsQPlus1++;
                    }

                    summary.verifiedCrossovers++;
                    summary.sumQ += q;
                    summary.sumV += v;
                    summary.sumSweepND += exactSweepND;
                    summary.sumHullVertices += trueHull.size();
                    summary.sumTotal2qND += totalNd2q.size();

                    if (q > summary.maxQSeen) summary.maxQSeen = q;
                    if (bound > summary.maxBoundSeen) summary.maxBoundSeen = bound;
                    if (exactSweepND > summary.maxSweepND) summary.maxSweepND = exactSweepND;
                    if (trueHull.size() > summary.maxHullVertices) summary.maxHullVertices = trueHull.size();
                    if (totalNd2q.size() > summary.maxTotal2qND) summary.maxTotal2qND = totalNd2q.size();
                } else if (q > maxExhaustiveQ) {
                    summary.skippedLargeQ++;
                }

                prev = rballfio.initialize(childSol);
                hillClimb(prev, n);
            }
        }
        return summary;
    }

    private static void printSummary(String label, VerificationSummary s) {
        System.out.println("=== " + label + " ===");
        System.out.printf(Locale.US, "Verified crossovers (1 <= q <= 16): %d (skipped q>16: %d, total attempts: %d)%n",
                s.verifiedCrossovers, s.skippedLargeQ, s.totalAttempts);
        if (s.verifiedCrossovers > 0) {
            System.out.printf(Locale.US, "  Avg q = %.2f (max=%d), Avg unanimous v = %.2f%n",
                    (double) s.sumQ / s.verifiedCrossovers, s.maxQSeen, (double) s.sumV / s.verifiedCrossovers);
            System.out.printf(Locale.US, "  MOPX Sweep ND:       avg=%.2f, max=%d (max q+1-v bound=%d)%n",
                    (double) s.sumSweepND / s.verifiedCrossovers, s.maxSweepND, s.maxBoundSeen);
            System.out.printf(Locale.US, "  True Upper Hull:     avg=%.2f, max=%d%n",
                    (double) s.sumHullVertices / s.verifiedCrossovers, s.maxHullVertices);
            System.out.printf(Locale.US, "  Total 2^q ND (incl. unsupported): avg=%.2f, max=%d, exceeded (q+1) in %d / %d cases (%.1f%%)%n",
                    (double) s.sumTotal2qND / s.verifiedCrossovers, s.maxTotal2qND,
                    s.total2qNDExceedsQPlus1, s.verifiedCrossovers,
                    100.0 * s.total2qNDExceedsQPlus1 / s.verifiedCrossovers);
            System.out.printf(Locale.US, "  Violations: (SweepND > q+1-v)=%d, (SweepND > q+1)=%d, (MissedHullVertices)=%d%n%n",
                    s.boundQPlus1MinusVViolations, s.boundQPlus1Violations, s.missedHullVertices);
        }
    }

    public static void main(String[] args) {
        ParetoConvexHullVerificationTest test = new ParetoConvexHullVerificationTest();
        test.testDarrellDec6AndDec8Examples();
        System.out.println("Darrell Dec 6 & Dec 8 analytical verification PASSED.");

        VerificationSummary s100 = runVerificationSuite(100, 2, 180, 0.25, 16);
        printSummary("NK-Landscape N=100, K=2, perturb=0.25 (2^q Exhaustive Oracle)", s100);

        VerificationSummary s1000a = runVerificationSuite(1000, 2, 120, 0.05, 16);
        printSummary("NK-Landscape N=1000, K=2, perturb=0.05 (2^q Exhaustive Oracle)", s1000a);

        VerificationSummary s1000b = runVerificationSuite(1000, 2, 120, 0.20, 16);
        printSummary("NK-Landscape N=1000, K=2, perturb=0.20 (2^q Exhaustive Oracle)", s1000b);
    }
}
