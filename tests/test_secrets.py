import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from zastor.secrets import find_secrets  # noqa: E402
import check_secrets  # noqa: E402


class SecretsTest(unittest.TestCase):
    def test_detects_each_kind(self):
        samples = {
            "google_api_key": "AI" + "za" + "B" * 35,
            "secret_key_sk": "s" + "k-" + "a1" * 15,
            "telegram_bot_token": "1234567890:" + "A" * 35,
            "github_token": "gh" + "p_" + "a" * 36,
            "aws_access_key": "AK" + "IA" + "A" * 16,
            "private_key_block": "-----BEGIN " + "RSA PRIVATE KEY-----",
            "assigned_secret": "api_key = " + "q" * 30,
        }
        for name, value in samples.items():
            self.assertIn(name, find_secrets("config: " + value), name)

    def test_placeholders_and_normal_text_are_fine(self):
        for text in ["GEMINI_API_KEY=paste-your-key-here", "ANTHROPIC_API_KEY=", "the token is a unit of text",
                     "password: your-password-goes-here-please", "Hello, how are you?"]:
            self.assertEqual(find_secrets(text), [], text)

    def test_the_repository_itself_is_clean(self):
        self.assertEqual(check_secrets.scan(check_secrets.candidate_files()), [])


if __name__ == "__main__":
    unittest.main()
