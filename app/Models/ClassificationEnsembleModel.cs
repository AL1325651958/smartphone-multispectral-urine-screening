using System.Text.Json;

namespace APP7341.Models;

// JSON property names remain compatible with previously saved prediction records.
public sealed record SpectrumPrediction(string ModelId, double Score, double Threshold, bool IsAboveThreshold)
{
    public string Label => IsAboveThreshold ? "MA > 300 mg/L" : "MA ≤ 300 mg/L";
}

/// <summary>Exact inference port of the retained AUC-selected classification ensemble.</summary>
public sealed class ClassificationEnsembleModel
{
    public const string Id = "UrinaryClassificationEnsemble";
    public const string AssetName = Id + ".json";
    private static readonly string[] Features = ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "IR"];
    private readonly Member[] _members;
    public double Threshold { get; }

    private ClassificationEnsembleModel(JsonElement root)
    {
        if (root.GetProperty("format_version").GetInt32() != 1 ||
            root.GetProperty("model_id").GetString() != Id ||
            !root.GetProperty("feature_names").EnumerateArray().Select(x => x.GetString()).SequenceEqual(Features))
            throw new InvalidDataException("Model format or channel order mismatch.");
        Threshold = root.GetProperty("threshold").GetDouble();
        _members = root.GetProperty("members").EnumerateArray().Select(x => new Member(x)).ToArray();
        if (!double.IsFinite(Threshold) || Threshold is <= 0 or >= 1 || _members.Length != 9 ||
            Math.Abs(_members.Sum(x => x.Weight) - 1) > 1e-12)
            throw new InvalidDataException("Invalid model weights or threshold.");
    }

    public static ClassificationEnsembleModel Load(Stream stream)
    {
        using var document = JsonDocument.Parse(stream);
        return new ClassificationEnsembleModel(document.RootElement);
    }

    public SpectrumPrediction Predict(IReadOnlyDictionary<string, double> spectrum)
    {
        ArgumentNullException.ThrowIfNull(spectrum);
        var x = new double[9];
        for (var i = 0; i < x.Length; i++)
        {
            if (!spectrum.TryGetValue(Features[i], out x[i]) || !double.IsFinite(x[i]) || x[i] < 0)
                throw new ArgumentException($"Channel {Features[i]} must be a valid non-negative value.", nameof(spectrum));
        }
        if (x.All(v => v == 0)) throw new InvalidOperationException("No valid spectrum to analyze.");
        var score = _members.Sum(member => member.Weight * member.Predict(x));
        if (!double.IsFinite(score) || score is < 0 or > 1)
            throw new InvalidOperationException("The model could not produce a valid score.");
        return new SpectrumPrediction(Id, score, Threshold, score >= Threshold);
    }

    private sealed class Member
    {
        public double Weight { get; }
        private readonly string _kind, _mode;
        private readonly double[] _mean, _scale;
        private readonly double[][] _train = [];
        private readonly double[] _radii = [], _dual = [];
        private readonly int[] _support = [];
        private readonly int _k;
        private readonly double _gamma, _intercept, _probA, _probB, _treeScale = 1, _treeBias;
        private readonly Tree[] _trees = [];
        private readonly Layer[] _layers = [];

        public Member(JsonElement p)
        {
            Weight = p.GetProperty("weight").GetDouble();
            _kind = p.GetProperty("kind").GetString()!;
            _mode = p.GetProperty("mode").GetString()!;
            _mean = Array(p.GetProperty("mean")); _scale = Array(p.GetProperty("scale"));
            var dimension = _mode switch { "raw" or "log" => 9, "shape27" => 27, "clr05_level" => 10, _ => 0 };
            if (dimension == 0 || _mean.Length != dimension || _scale.Length != dimension ||
                _mean.Concat(_scale).Any(x => !double.IsFinite(x)) || _scale.Any(x => x <= 0) ||
                !double.IsFinite(Weight) || Weight <= 0)
                throw new InvalidDataException("Invalid preprocessing parameters.");
            switch (_kind)
            {
                case "local_svm":
                    _train = Matrix(p.GetProperty("train")); _radii = Array(p.GetProperty("radii"));
                    _support = p.GetProperty("support").EnumerateArray().Select(x => x.GetInt32()).ToArray();
                    _dual = Array(p.GetProperty("dual")); _k = p.GetProperty("k").GetInt32();
                    _gamma = p.GetProperty("gamma").GetDouble(); _intercept = p.GetProperty("intercept").GetDouble();
                    _probA = p.GetProperty("prob_a").GetDouble(); _probB = p.GetProperty("prob_b").GetDouble();
                    if (_train.Length != 500 || _train.Any(x => x.Length != dimension || x.Any(v => !double.IsFinite(v))) ||
                        _radii.Length != 500 || _radii.Any(x => !double.IsFinite(x) || x < 0) ||
                        _k < 1 || _k > 500 || _support.Length != _dual.Length ||
                        _support.Any(x => x < 0 || x >= 500) || _dual.Any(x => !double.IsFinite(x)) ||
                        new[] { _gamma, _intercept, _probA, _probB }.Any(x => !double.IsFinite(x)))
                        throw new InvalidDataException("Invalid kernel parameters.");
                    break;
                case "catboost":
                    _trees = p.GetProperty("trees").EnumerateArray().Select(x => new Tree(x, dimension)).ToArray();
                    _treeScale = p.GetProperty("tree_scale").GetDouble(); _treeBias = p.GetProperty("tree_bias").GetDouble();
                    if (_trees.Length == 0 || !double.IsFinite(_treeScale) || !double.IsFinite(_treeBias))
                        throw new InvalidDataException("Invalid tree parameters.");
                    break;
                case "mlp":
                    _layers = p.GetProperty("layers").EnumerateArray().Select(x => new Layer(x)).ToArray();
                    var previous = dimension;
                    foreach (var layer in _layers)
                    {
                        if (layer.Weights.Length != previous || layer.Weights.Any(x => x.Length != layer.Bias.Length || x.Any(v => !double.IsFinite(v))) ||
                            layer.Bias.Any(x => !double.IsFinite(x))) throw new InvalidDataException("Invalid neural network parameters.");
                        previous = layer.Bias.Length;
                    }
                    if (_layers.Length != 3 || previous != 1) throw new InvalidDataException("Invalid neural network dimensions.");
                    break;
                default: throw new InvalidDataException("Unsupported ensemble member.");
            }
        }

        public double Predict(double[] x)
        {
            var z = Transform(x, _mode);
            for (var i = 0; i < z.Length; i++) z[i] = (z[i] - _mean[i]) / _scale[i];
            if (z.Any(v => !double.IsFinite(v))) throw new ArgumentException("Spectrum values exceed the supported range.");
            switch (_kind)
            {
                case "local_svm":
                    var distances = new double[_train.Length];
                    for (var i = 0; i < _train.Length; i++)
                        for (var j = 0; j < z.Length; j++)
                        {
                            var d = z[j] - _train[i][j]; distances[i] += d * d;
                        }
                    var sorted = (double[])distances.Clone(); System.Array.Sort(sorted);
                    var radius = Math.Sqrt(sorted[_k - 1]);
                    var decision = _intercept;
                    for (var i = 0; i < _support.Length; i++)
                    {
                        var index = _support[i];
                        decision += _dual[i] * Math.Exp(-_gamma * distances[index] / Math.Max(radius * _radii[index], 1e-8));
                    }
                    // Use LIBSVM's internal decision orientation and probability coupling.
                    var r01 = Math.Clamp(Sigmoid(-(_probA * decision + _probB)), 1e-7, 1 - 1e-7);
                    return CoupleBinary(r01);
                case "catboost":
                    // CatBoost quantises numeric inputs as float32 before split comparisons.
                    var floats = z.Select(v => (float)v).ToArray();
                    var value = 0d;
                    foreach (var tree in _trees)
                    {
                        var leaf = 0;
                        for (var j = 0; j < tree.Features.Length; j++)
                            if (floats[tree.Features[j]] > tree.Borders[j]) leaf |= 1 << j;
                        value += tree.Leaves[leaf];
                    }
                    return Sigmoid(_treeScale * value + _treeBias);
                default:
                    for (var l = 0; l < _layers.Length; l++)
                    {
                        var layer = _layers[l]; var next = (double[])layer.Bias.Clone();
                        for (var j = 0; j < next.Length; j++)
                        {
                            for (var i = 0; i < z.Length; i++) next[j] += z[i] * layer.Weights[i][j];
                            next[j] = l == _layers.Length - 1 ? Sigmoid(next[j]) : Math.Tanh(next[j]);
                        }
                        z = next;
                    }
                    return z[0];
            }
        }
    }

    private sealed class Tree
    {
        public readonly int[] Features;
        public readonly double[] Borders, Leaves;
        public Tree(JsonElement p, int dimensions)
        {
            Features = p.GetProperty("features").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            Borders = Array(p.GetProperty("borders")); Leaves = Array(p.GetProperty("leaves"));
            if (Features.Length > 16 || Features.Length != Borders.Length || Leaves.Length != 1 << Features.Length ||
                Features.Any(x => x < 0 || x >= dimensions) || Borders.Concat(Leaves).Any(x => !double.IsFinite(x)))
                throw new InvalidDataException("Invalid decision tree.");
        }
    }
    private sealed class Layer(JsonElement p)
    {
        public readonly double[][] Weights = Matrix(p.GetProperty("weights"));
        public readonly double[] Bias = Array(p.GetProperty("bias"));
    }

    private static double[] Transform(double[] x, string mode)
    {
        if (mode == "raw") return (double[])x.Clone();
        var log = x.Select(v => Math.Log(1 + v)).ToArray();
        if (mode == "log") return log;
        if (mode == "clr05_level")
        {
            var clr = x.Select(v => Math.Log(v + .5)).ToArray(); var centre = clr.Average();
            return clr.Select(v => v - centre).Append(Math.Log(1 + x.Sum())).ToArray();
        }
        var mean = log.Take(8).Average();
        var std = Math.Sqrt(log.Take(8).Sum(v => (v - mean) * (v - mean)) / 8);
        return log.Concat(log.Select(v => v - mean))
            .Concat(Enumerable.Range(0, 7).Select(i => log[i + 1] - log[i]))
            .Append(log[8] - log[0]).Append(std).ToArray();
    }

    // Same iterative two-class coupling used by the original LIBSVM predict_proba.
    private static double CoupleBinary(double r01)
    {
        var r10 = 1 - r01;
        double[,] q = { { r10 * r10, -r10 * r01 }, { -r10 * r01, r01 * r01 } };
        double[] p = [.5, .5], qp = new double[2];
        for (var iter = 0; iter < 100; iter++)
        {
            var pqp = 0d;
            for (var t = 0; t < 2; t++) { qp[t] = q[t, 0] * p[0] + q[t, 1] * p[1]; pqp += p[t] * qp[t]; }
            if (Math.Max(Math.Abs(qp[0] - pqp), Math.Abs(qp[1] - pqp)) < .0025) break;
            for (var t = 0; t < 2; t++)
            {
                var diff = (-qp[t] + pqp) / q[t, t]; p[t] += diff;
                pqp = (pqp + diff * (diff * q[t, t] + 2 * qp[t])) / ((1 + diff) * (1 + diff));
                for (var j = 0; j < 2; j++) { qp[j] = (qp[j] + diff * q[t, j]) / (1 + diff); p[j] /= 1 + diff; }
            }
        }
        return p[1];
    }
    private static double Sigmoid(double x) => x >= 0 ? 1 / (1 + Math.Exp(-x)) : Math.Exp(x) / (1 + Math.Exp(x));
    private static double[] Array(JsonElement e) => e.EnumerateArray().Select(x => x.GetDouble()).ToArray();
    private static double[][] Matrix(JsonElement e) => e.EnumerateArray().Select(Array).ToArray();
}
