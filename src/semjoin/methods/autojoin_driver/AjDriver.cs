// Driver for the released Auto-Join DLLs (Zhu, He, Chaudhuri, VLDB 2017), modeled on the shipped Demo/Program.cs.
// This file is ours (no Microsoft code). The DLLs it calls are research-only licensed: never commit them.
//
// Usage: mono AjDriver.exe <workdir>
//   reads  <workdir>/params.txt  (key=value lines; see Param() calls below for keys and defaults)
//          <workdir>/source.txt  one value per line (escaped: \\ \n \r \t), our source = the messy side
//          <workdir>/target.txt  one value per line, our target = the reference side
//   writes <workdir>/result.json (status, learned join paths, matches as row indices in the orientation the
//          library chose: [aj_source_row, aj_target_row(, sim)], see "aj_source_table")
// Exit code: 0 = ran (with or without a join path), 2 = exception (result.json has status "error"), 3 = bad usage.
//
// Differences from the demo, all deliberate (docs/baselines-plan.md, section 1):
//   - tables are built in memory from the value lists (single column), not read from CSV;
//   - no DropLongTextColumns / DropNumericalColumns (they can drop the key column);
//   - the "Score < min_path_score" cutoff (demo: 2) is a parameter;
//   - also outputs, for each of OUR source values, its best fuzzy candidate (for PR curves);
//   - on_no_transform=fuzzy runs the same constrained fuzzy join on the raw values when no join path is found.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using Microsoft.DataIntegration.AutoJoin.Common;
using Microsoft.DataIntegration.AutoJoin.JoinGuru;

class AjDriver {
  static Dictionary<string, string> P = new Dictionary<string, string>();

  static string Param(string key, string dflt) { string v; return P.TryGetValue(key, out v) ? v : dflt; }
  static int ParamInt(string key, int dflt) { return int.Parse(Param(key, dflt.ToString(CultureInfo.InvariantCulture)), CultureInfo.InvariantCulture); }
  static double ParamDouble(string key, double dflt) { return double.Parse(Param(key, dflt.ToString("R", CultureInfo.InvariantCulture)), CultureInfo.InvariantCulture); }
  static bool ParamBool(string key, bool dflt) { return Param(key, dflt ? "1" : "0") == "1"; }

  static string Unescape(string s) {
    var sb = new StringBuilder(s.Length);
    for (int i = 0; i < s.Length; i++) {
      char c = s[i];
      if (c == '\\' && i + 1 < s.Length) {
        char n = s[++i];
        if (n == 'n') sb.Append('\n'); else if (n == 'r') sb.Append('\r'); else if (n == 't') sb.Append('\t');
        else sb.Append(n);
      } else sb.Append(c);
    }
    return sb.ToString();
  }

  static List<string> ReadValues(string path) {
    var vals = new List<string>();
    foreach (var line in File.ReadAllLines(path, new UTF8Encoding(false))) vals.Add(Unescape(line));
    return vals;
  }

  static string J(string s) {
    if (s == null) return "null";
    var sb = new StringBuilder("\"");
    foreach (char c in s) {
      switch (c) {
        case '"': sb.Append("\\\""); break;
        case '\\': sb.Append("\\\\"); break;
        case '\n': sb.Append("\\n"); break;
        case '\r': sb.Append("\\r"); break;
        case '\t': sb.Append("\\t"); break;
        default:
          if (c < 0x20) sb.Append("\\u" + ((int)c).ToString("x4")); else sb.Append(c);
          break;
      }
    }
    return sb.Append('"').ToString();
  }
  static string J(double d) {
    if (double.IsNaN(d) || double.IsInfinity(d)) return "null";
    return d.ToString("R", CultureInfo.InvariantCulture);
  }
  static string J(bool b) { return b ? "true" : "false"; }

  static Table MakeTable(string name, List<string> values) {
    return new Table(name, new List<string> { "value" }, values.Select(v => new[] { v }));
  }

  static string Cell(CompositeColumn c, int row) { return string.Join(" ", c.GetAt(row)); }

  static int Main(string[] args) {
    if (args.Length < 1) { Console.Error.WriteLine("usage: mono AjDriver.exe <workdir>"); return 3; }
    string work = args[0];
    string resultPath = Path.Combine(work, "result.json");
    var sw = Stopwatch.StartNew();
    var o = new StringBuilder();
    try {
      foreach (var line in File.ReadAllLines(Path.Combine(work, "params.txt"))) {
        int k = line.IndexOf('=');
        if (k > 0) P[line.Substring(0, k).Trim()] = line.Substring(k + 1).Trim();
      }
      var srcVals = ReadValues(Path.Combine(work, "source.txt"));
      var tgtVals = ReadValues(Path.Combine(work, "target.txt"));
      Table srcT = MakeTable("source", srcVals), tgtT = MakeTable("target", tgtVals);

      var guru = new JoinGuru("\u0000", "");
      guru.Add(srcT); guru.Add(tgtT);
      double tIndex = sw.Elapsed.TotalSeconds;
      var jp = new JoinGuruParameter {
        MinQ = ParamInt("min_q", 3),
        MaxCompositeColumnSize = 1, CompositeColumnSupportThreshold = 1.0,
        NumRowMatch = ParamInt("num_row_match", 6),
        MaxNumTry = ParamInt("num_tries", 64),
        MaxNumExample = ParamInt("max_num_example", 16),
        ExampleBatchSize = ParamInt("example_batch_size", 4),
        ProbeTimeSampleSize = ParamInt("probe_sample_size", 50),
        QGramMatchMode = QGramRowMatchMode.Recall,
        UseMultiProcess = false };
      bool success;
      IList<JoinPath> paths = guru.ComputeJoinPaths(jp, out success);
      double tPaths = sw.Elapsed.TotalSeconds;
      int nPaths = paths == null ? 0 : paths.Count;
      double minScore = ParamDouble("min_path_score", 2.0);
      // stable sort: among equal scores keep the library's order (the demo takes paths.First())
      var sorted = nPaths == 0 ? new List<JoinPath>() : paths.OrderByDescending(x => x.Score).ToList();
      bool havePath = success && sorted.Count > 0 && sorted[0].Score >= minScore;

      o.Append("{\n");
      o.Append("\"driver_version\": 1,\n");
      o.Append($"\"n_source_rows\": {srcT.RowCount}, \"n_target_rows\": {tgtT.RowCount},\n");
      o.Append($"\"library_success\": {J(success)}, \"n_paths\": {nPaths},\n");
      o.Append("\"paths\": [");
      int maxLog = ParamInt("max_paths_logged", 5);
      for (int i = 0; i < Math.Min(maxLog, sorted.Count); i++) {
        var p = sorted[i];
        var gp = p as JoinGuruJoinPath;
        string prog = gp == null ? null : string.Join("\n||\n", gp.Transformations.Select(t => t.ToString()));
        int nEx = (gp != null && gp.ExamplesUsed != null && gp.ExamplesUsed.Item1 != null) ? gp.ExamplesUsed.Item1.Count : -1;
        o.Append(i == 0 ? "\n" : ",\n");
        o.Append($" {{\"score\": {J(p.Score)}, \"source_join_perc\": {J(p.SourceJoinPerc)}, \"target_join_perc\": {J(p.TargetJoinPerc)}, " +
                 $"\"source_table\": {J(p.SourceTable.Name)}, \"target_table\": {J(p.TargetTable.Name)}, \"n_examples_used\": {nEx}, \"program\": {J(prog)}}}");
      }
      o.Append("],\n");

      string onNo = Param("on_no_transform", "empty");
      CompositeColumn S = null, T = null;
      string ajSource = "source", status;
      if (havePath) {
        var best = sorted[0];
        S = best.SourceMatchingColumn; T = best.TargetMatchingColumn; ajSource = best.SourceTable.Name;
        status = "ok";
      } else if (onNo == "fuzzy") {
        S = srcT.GetCompositeColumn(new List<int> { 0 }); T = tgtT.GetCompositeColumn(new List<int> { 0 });
        status = "fallback_fuzzy";
      } else {
        status = "no_join_path";
      }
      o.Append($"\"status\": {J(status)}, \"min_path_score\": {J(minScore)},\n");
      o.Append($"\"aj_source_table\": {J(S == null ? null : ajSource)},\n");
      o.Append($"\"t_index_s\": {J(tIndex)}, \"t_paths_s\": {J(tPaths - tIndex)},\n");

      if (S != null) {
        var analyzer = Analyzer.CreateMultiStringQGramAnalyzer(ParamInt("fuzzy_q", 2));
        Func<ICollection<string>, ICollection<string>, double> sim = (a, b) => SimilarityFunction.Jaccard(a, b);
        Func<int, int, double> simRows = (si, ti) => sim(analyzer(S.GetAt(si)), analyzer(T.GetAt(ti)));

        o.Append("\"transformed\": [");
        for (int i = 0; i < S.RowCount; i++) o.Append(i == 0 ? "" : ", ").Append(J(Cell(S, i)));
        o.Append("],\n");

        double t0 = sw.Elapsed.TotalSeconds;
        var eq = havePath ? TableJoin.EqualityJoinRowMatches(S, T).ToList() : new List<Match>();
        o.Append("\"eq\": [");
        for (int i = 0; i < eq.Count; i++) o.Append(i == 0 ? "" : ", ").Append($"[{eq[i].SourceIndex}, {eq[i].TargetIndex}]");
        o.Append("],\n");
        double t1 = sw.Elapsed.TotalSeconds;

        bool doFuzzy = ParamBool("fuzzy_join", true) || !havePath;
        if (doFuzzy) {
          // The library sets the fuzzy join's multiplicity cap from the equality join and throws when that join is
          // empty ("Maximum multiplicity is 0"), which is always the case for the raw-value fallback on data with no
          // exact matches. Then we pass the cap explicitly (fallback_max_multiplicity, default 1: the multiplicity of
          // any non-empty equality join between two columns of distinct values).
          FuzzyJoinGuru fg; bool forced = false;
          try { fg = new FuzzyJoinGuru(S, T, analyzer); }
          catch (Exception e) when (e.Message.Contains("Maximum multiplicity is 0")) {
            fg = new FuzzyJoinGuru(S, T, analyzer, ParamInt("fallback_max_multiplicity", 1)); forced = true;
          }
          o.Append($"\"max_multiplicity_forced\": {J(forced)},\n");
          double thr; List<Match> fz; string mode;
          if (fg.OptimizeSimilarityThreshold(sim, ParamDouble("fuzzy_delta", 0.05), out thr)) {
            mode = "threshold"; fz = TableJoin.FuzzyJoinThresholdRowMatches(S, T, analyzer, sim, thr).ToList();
          } else {
            mode = "best_match"; fz = TableJoin.FuzzyJoinBestMatchRowMatches(S, T, analyzer, sim).ToList();
          }
          o.Append($"\"fuzzy_mode\": {J(mode)}, \"fuzzy_threshold\": {J(thr)}, \"max_multiplicity\": {fg.MaxMultiplicity},\n");
          o.Append("\"fuzzy\": [");
          for (int i = 0; i < fz.Count; i++)
            o.Append(i == 0 ? "" : ", ").Append($"[{fz[i].SourceIndex}, {fz[i].TargetIndex}, {J(simRows(fz[i].SourceIndex, fz[i].TargetIndex))}]");
          o.Append("],\n");
        }
        double t2 = sw.Elapsed.TotalSeconds;

        if (ParamBool("best_candidates", true)) {
          // best candidate for each row of OUR source table, written in the library's orientation
          List<Match> bm; bool flip = ajSource != "source";
          bm = flip ? TableJoin.FuzzyJoinBestMatchRowMatches(T, S, analyzer, sim).ToList()
                    : TableJoin.FuzzyJoinBestMatchRowMatches(S, T, analyzer, sim).ToList();
          o.Append("\"best\": [");
          for (int i = 0; i < bm.Count; i++) {
            int a = flip ? bm[i].TargetIndex : bm[i].SourceIndex, b = flip ? bm[i].SourceIndex : bm[i].TargetIndex;
            o.Append(i == 0 ? "" : ", ").Append($"[{a}, {b}, {J(simRows(a, b))}]");
          }
          o.Append("],\n");
        }
        double t3 = sw.Elapsed.TotalSeconds;
        o.Append($"\"t_eq_s\": {J(t1 - t0)}, \"t_fuzzy_s\": {J(t2 - t1)}, \"t_best_s\": {J(t3 - t2)},\n");
      }
      o.Append($"\"t_total_s\": {J(sw.Elapsed.TotalSeconds)}\n}}\n");
      File.WriteAllText(resultPath, o.ToString(), new UTF8Encoding(false));
      Console.WriteLine($"{status} n_paths={nPaths} total_s={sw.Elapsed.TotalSeconds:F2}");
      return 0;
    } catch (Exception e) {
      File.WriteAllText(resultPath, "{\"status\": \"error\", \"error\": " + J(e.ToString()) + "}\n", new UTF8Encoding(false));
      Console.Error.WriteLine("EXCEPTION " + e);
      return 2;
    }
  }
}
