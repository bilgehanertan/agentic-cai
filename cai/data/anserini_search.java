import io.anserini.search.ScoredDoc;
import io.anserini.search.SimpleSearcher;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

public class AnseriniSearch {
  public static void main(String[] args) throws Exception {
    List<String> qids = new ArrayList<>(), queries = new ArrayList<>();
    for (String line : Files.readAllLines(Path.of(args[1]))) {
      String[] f = line.split("\t", 2);
      qids.add(f[0]);
      queries.add(f[1]);
    }
    try (SimpleSearcher searcher = new SimpleSearcher(args[0]);
         PrintWriter out = new PrintWriter(Files.newBufferedWriter(Path.of(args[2])))) {
      Map<String, ScoredDoc[]> hits = searcher.batch_search(queries, qids, Integer.parseInt(args[3]),
                                                            Integer.parseInt(args[4]));
      for (String qid : qids) {
        ScoredDoc[] ranked = hits.get(qid);
        for (int i = 0; i < ranked.length; i++) {
          out.printf("%s Q0 %s %d %.6f Anserini%n", qid, ranked[i].docid, i + 1, ranked[i].score);
        }
      }
      if (out.checkError()) throw new java.io.IOException("writing " + args[2] + " failed");
    }
  }
}
