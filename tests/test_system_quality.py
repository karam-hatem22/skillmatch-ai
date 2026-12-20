"""Reproducible checks against the bundled ESCO dataset and model cache."""
import http.client
import json
import threading
import unittest
from urllib.parse import quote
from http.server import ThreadingHTTPServer

import pymupdf

from cv_parser import CVSkillExtractor, extract_text
from recommender import get_recommender
from resume_parser import ResumeParser
import server


CASES = {
    "Data Science": ["Python", "Machine Learning", "SQL", "Data Analysis"],
    "Web Development": ["HTML", "CSS", "JavaScript", "React", "Node.js"],
    "Cybersecurity": ["Network Security", "Penetration Testing", "Linux", "Cryptography"],
}


class RecommendationQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec = get_recommender()

    def test_data_science_uses_direct_skill_links_and_caps_scores(self):
        recs = self.rec.recommend(CASES["Data Science"], top_k=10, explain=False)
        self.assertTrue(recs)
        labels = [row["occupation_label"] for row in recs]
        self.assertTrue(any("computer vision" in label or "database" in label or "data" in label for label in labels))
        environmental = next(row for row in recs if row["occupation_label"] == "environmental engineer")
        self.assertEqual(environmental["recommendation_strength"], "weak")
        self.assertEqual(len(recs), min(10, len(recs)))
        self.assertTrue(all(0 <= row["match_pct"] <= 100 for row in recs))
        self.assertTrue(all(len(row["matching_skills"]) >= 2 for row in recs))
        self.assertTrue(all((row["match_pct"] < 35) == (row["recommendation_strength"] == "weak") for row in recs))
        self.assertEqual([row["match_pct"] for row in recs], sorted((row["match_pct"] for row in recs), reverse=True))

    def test_web_skills_are_not_fabricated(self):
        resolved = self.rec.resolve_skill_inputs(CASES["Web Development"])
        self.assertEqual(set(resolved["unknown_skills"]), {"HTML", "React", "Node.js"})
        self.assertEqual(set(resolved["known_skills"]), {"CSS", "JavaScript"})
        recs = self.rec.recommend(CASES["Web Development"], top_k=10, explain=False)
        self.assertTrue(any("web developer" in row["occupation_label"] or "web designer" in row["occupation_label"] for row in recs))
        # Unsupported entries remain in the score denominator.
        self.assertLess(recs[0]["match_pct"], 60)

    def test_original_mixed_profile_puts_database_roles_first_and_labels_weak_links(self):
        skills = ["Python", "Machine Learning", "Data Analysis", "MySQL", "Agile Project Management"]
        recs = self.rec.recommend(skills, top_k=10, explain=False)
        self.assertIn("database designer", recs[0]["occupation_label"])
        by_label = {row["occupation_label"]: row for row in recs}
        for label in ["environmental engineer", "microelectronics materials engineer", "military engineer"]:
            self.assertIn(label, by_label)
            self.assertEqual(by_label[label]["recommendation_strength"], "weak")

    def test_random_forest_feature_importance_is_cached_and_normalized(self):
        model = self.rec.registry.rf_model
        first = model._feature_importances()
        second = model._feature_importances()
        self.assertIs(first, second)
        self.assertAlmostEqual(float(first.sum()), 1.0, places=6)

    def test_cybersecurity_unsupported_terms_remain_unknown(self):
        resolved = self.rec.resolve_skill_inputs(CASES["Cybersecurity"])
        self.assertEqual(resolved["known_skills"], [])
        self.assertEqual(set(resolved["unknown_skills"]), set(CASES["Cybersecurity"]))
        self.assertEqual(self.rec.recommend(CASES["Cybersecurity"], explain=False), [])

    def test_only_unambiguous_esco_alternative_labels_resolve(self):
        self.assertEqual(self.rec._resolve_skills(["Cybersecurity"]), self.rec._resolve_skills(["cyber security"]))
        self.assertEqual(self.rec._resolve_skills(["Python"]), self.rec._resolve_skills(["Python (computer programming)"]))
        for ambiguous_or_unrelated in ["Data Analysis", "React", "Network Security", "Linux", "Cryptography"]:
            if ambiguous_or_unrelated == "Data Analysis":
                # This common phrase resolves only through the explicit, validated
                # project alias; ESCO also uses it as a broad alternate for statistics.
                self.assertEqual(self.rec.data.find_skill_by_label(ambiguous_or_unrelated), None)
            else:
                self.assertIsNone(self.rec.data.find_skill_by_label(ambiguous_or_unrelated))

    def test_esco_cybersecurity_labels_retrieve_security_occupations(self):
        # These are the actual supported preferred labels in this local ESCO dump.
        esco_skills = ["cyber security", "penetration testing tool", "Kali Linux", "ICT encryption"]
        recs = self.rec.recommend(esco_skills, top_k=10, explain=False)
        self.assertTrue(recs)
        self.assertIn("hacker", recs[0]["occupation_label"])

    def test_skill_gap_is_consistent_and_splits_required_types(self):
        cases = [CASES["Data Science"], ["MySQL", "Python", "Agile Project Management"]]
        for skills in cases:
            uris = self.rec._resolve_skills(skills)
            recs = self.rec.recommend(skills, top_k=5, explain=False)
            self.assertTrue(recs)
            gap = self.rec.skill_gap_for_occupation(recs[0]["occupation_uri"], uris)
            self.assertEqual(gap["match_pct"], recs[0]["match_pct"])
            essential_total = len(self.rec.data.occ_essential[recs[0]["occupation_uri"]])
            essential_matched = len(set(uris) & set(self.rec.data.occ_essential[recs[0]["occupation_uri"]]))
            self.assertAlmostEqual(gap["gap_pct"], round((essential_total - essential_matched) / max(1, essential_total) * 100, 1))
            self.assertIn("optional_missing", gap)
            self.assertTrue(all(step["priority"] in {"Essential", "Optional"} for step in gap["learning_path"]))


class CVParserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = get_recommender().data
        cls.extractor = CVSkillExtractor(cls.data)
        cls.resume_parser = ResumeParser(cls.data)

    def test_exact_matches_deduplicate_and_do_not_match_substrings(self):
        text = "Skills: Python (computer programming), Python (computer programming). I enjoy skiing and singing."
        rows = self.extractor.extract_from_text(text)
        self.assertEqual(sum(row["label"] == "Python (computer programming)" for row in rows), 1)
        self.assertFalse(any(row["label"].casefold() in {"ski", "sing", "r"} for row in rows))
        self.assertTrue(all("confidence" not in row for row in rows))
        alt_rows = self.extractor.extract_from_text("Cybersecurity")
        self.assertTrue(any(row["label"] == "cyber security" and row["match_type"] == "esco_alias" for row in alt_rows))

    def test_resume_parser_does_not_map_common_partial_words(self):
        rows = self.resume_parser.parse("Data analysis skills and experience.", fuzzy=False)
        self.assertFalse(any(row["label"].casefold() == "data" for row in rows))
        self.assertIsNone(self.data.find_skill_by_label("data"))
        aliases = self.resume_parser.parse("Cybersecurity", fuzzy=False)
        self.assertTrue(any(row["label"] == "cyber security" and row["match_type"] == "esco_alias" for row in aliases))

    def test_pdf_extraction_and_invalid_pdf_error(self):
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Python (computer programming) and SQL")
        payload = doc.tobytes()
        doc.close()
        text = extract_text(payload, "resume.pdf")
        rows = self.extractor.extract_from_text(text)
        self.assertTrue(any("Python" in row["label"] for row in rows))
        with self.assertRaises(RuntimeError):
            extract_text(b"not a pdf", "bad.pdf")


class ApiSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.SkillMatchHandler)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.thread.join(timeout=3)
        cls.httpd.server_close()

    def request(self, method, path, payload=None, content_type="application/json"):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        body = json.dumps(payload).encode() if payload is not None and content_type == "application/json" else payload
        headers = {"Content-Type": content_type} if body is not None else {}
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        data = response.read()
        conn.close()
        return response.status, json.loads(data) if response.getheader("Content-Type", "").startswith("application/json") else data

    def test_health_recommend_resume_gap_and_pdf_upload(self):
        status, home = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"SkillMatch", home)
        status, health = self.request("GET", "/api/health")
        self.assertEqual(status, 200)
        for path in ["/api/occupations?q=web&limit=10", "/api/insights", "/api/benchmark"]:
            status, _ = self.request("GET", path)
            self.assertEqual(status, 200, path)
        status, skills = self.request("GET", "/api/skills?q=python&limit=10")
        self.assertEqual(status, 200)
        self.assertTrue(any("python" in row["label"].casefold() for row in skills["skills"]))
        status, aliases = self.request("GET", "/api/skills?q=cybersecurity&limit=10")
        self.assertEqual(status, 200)
        self.assertTrue(any(row["label"] == "cyber security" for row in aliases["skills"]))
        status, result = self.request("POST", "/api/recommend", {"skills": CASES["Data Science"], "top_k": 10, "explain": False})
        self.assertEqual(status, 200)
        self.assertTrue(result["results"])
        self.assertIn("unknown_skills", result)
        uri = result["results"][0]["occupation_uri"]
        status, gap = self.request("GET", "/api/gap?occ=" + quote(uri, safe="") + "&skills=" + quote(",".join(self.rec_uris()), safe=""))
        self.assertEqual(status, 200)
        self.assertIn("essential_missing", gap)
        status, parsed = self.request("POST", "/api/resume", {"text": "Python (computer programming) and SQL"})
        self.assertEqual(status, 200)
        self.assertGreater(parsed["skill_count"], 0)
        career_uri = get_recommender().data.occupation_list()[0]["uri"]
        status, career_path = self.request("POST", "/api/career_path", {"skills": self.rec_uris(), "occupation_uri": career_uri})
        self.assertEqual(status, 200)
        self.assertIn("stages", career_path)

        doc = pymupdf.open(); page = doc.new_page(); page.insert_text((72, 72), "Python (computer programming) SQL")
        pdf = doc.tobytes(); doc.close()
        boundary = "----skillmatch-test"
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"cv\"; filename=\"cv.pdf\"\r\nContent-Type: application/pdf\r\n\r\n".encode() + pdf + f"\r\n--{boundary}--\r\n".encode())
        status, uploaded = self.request("POST", "/api/cv_upload", body, f"multipart/form-data; boundary={boundary}")
        self.assertEqual(status, 200, uploaded)
        self.assertGreater(uploaded["skill_count"], 0)

    @staticmethod
    def rec_uris():
        rec = get_recommender()
        return rec._resolve_skills(CASES["Data Science"])


if __name__ == "__main__":
    unittest.main()
