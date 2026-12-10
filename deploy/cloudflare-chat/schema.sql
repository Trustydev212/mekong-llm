-- Chat turns and feedback from the public web chat (no IPs are stored).
CREATE TABLE IF NOT EXISTS chats (
  id TEXT PRIMARY KEY,
  ts TEXT NOT NULL,
  mode TEXT,
  passage TEXT,
  question TEXT,
  answer TEXT,
  ms INTEGER,
  cut INTEGER
);
CREATE TABLE IF NOT EXISTS feedback (
  id TEXT NOT NULL,
  ts TEXT NOT NULL,
  rating TEXT NOT NULL,
  note TEXT
);
CREATE INDEX IF NOT EXISTS feedback_id ON feedback (id);
