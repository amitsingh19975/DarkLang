// The same workloads as perf.rs for HotSpot: javac Perf.java && java -Xmx4g Perf (compare the "jit" and "tiered" columns of perf with warm and cold here).
import java.util.function.LongSupplier;

/** The workloads of crates/mlir/examples/perf.rs, with the same sizes: ns per unit, from the first call (cold) and at best once warm. */
public class Perf {
    static long fib(long n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }

    static long spin(long n) {
        long c = 0;
        for (long i = 0; i < n; i++) { long p = c + i; c = p ^ i; }
        return c;
    }

    static long collatz(long n) {
        long best = 0;
        for (long i = 1; i < n; i++) {
            long x = i, len = 0;
            while (x != 1) {
                if (x % 2 == 1) x = x * 3 + 1; else x = x / 2;
                len++;
            }
            if (len > best) best = len;
        }
        return best;
    }

    static long sieve(long n) {
        byte[] p = new byte[(int) n];
        for (int i = 0; i < n; i++) p[i] = 1;
        long c = 0;
        for (long i = 2; i < n; i++) {
            boolean prime = p[(int) i] != 0;
            if (prime && i * i < n) for (long j = i * i; j < n; j += i) p[(int) j] = 0;
            if (prime) c++;
        }
        return c;
    }

    static long matmul(long nn) {
        int n = (int) nn;
        double[] a = new double[n * n], b = new double[n * n], c = new double[n * n];
        for (int i = 0; i < n * n; i++) { a[i] = 1.5; b[i] = 1.5; }
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) {
                double s = 0;
                for (int k = 0; k < n; k++) s += a[i * n + k] * b[k * n + j];
                c[i * n + j] = s;
            }
        return (long) c[(n - 1) * n + n - 1];
    }

    static long poly(long x, long k) {
        long c = 0;
        for (long i = 0; i < k; i++) { long p = x + i, q = x ^ i; c += p * q; }
        return c;
    }

    static long calls(long reps) {
        long c = 0;
        for (long i = 0; i < reps; i++) c += poly(i, 8);
        return c;
    }

    static long points(long n) {
        long[] p = new long[(int) n * 2];
        for (int i = 0; i < n; i++) { p[2 * i] = i; p[2 * i + 1] = 1; }
        long sum = 0;
        for (int i = 0; i < n; i++) sum += p[2 * i] + p[2 * i + 1];
        return sum;
    }

    static double fibUnits(long n) {
        double a = 0, b = 1;
        for (long i = 0; i <= n; i++) { double t = a + b; a = b; b = t; }
        return 2 * a - 1;
    }

    static void run(String name, LongSupplier f, double units) {
        long t0 = System.nanoTime();
        long r = f.getAsLong();
        double cold = (System.nanoTime() - t0) / units;
        double best = Double.MAX_VALUE;
        for (int i = 0; i < 6; i++) {
            long t = System.nanoTime();
            r ^= f.getAsLong();
            best = Math.min(best, (System.nanoTime() - t) / units);
        }
        System.out.printf("%-8s %8.3f %8.3f   (%d)%n", name, best, cold, r & 1);
    }

    public static void main(String[] args) {
        System.out.println("             warm ns/u  cold ns/u");
        run("fib", () -> fib(38), fibUnits(38));
        run("spin", () -> spin(500_000_000L), 500_000_000.0);
        run("collatz", () -> collatz(3_000_000L), 3_000_000.0 * 100);
        run("sieve", () -> sieve(100_000_000L), 100_000_000.0);
        run("matmul", () -> matmul(512), Math.pow(512, 3));
        run("calls", () -> calls(30_000_000L), 30_000_000.0 * 8);
        run("structs", () -> points(50_000_000L), 50_000_000.0);
    }
}
