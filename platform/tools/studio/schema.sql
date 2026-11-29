-- Avaz website data (D1 "avaz-site", binding DB): see worker/src/index.js
CREATE TABLE IF NOT EXISTS visitors (
  visitor_id TEXT PRIMARY KEY, first_seen INTEGER, last_seen INTEGER, page_views INTEGER DEFAULT 0,
  ip TEXT, country TEXT, city TEXT, ua TEXT, device TEXT, os TEXT, browser TEXT, referrer TEXT, screen TEXT, lang TEXT, tz TEXT,
  tester_id TEXT);
CREATE TABLE IF NOT EXISTS testers (
  id TEXT PRIMARY KEY, created INTEGER, name TEXT, email TEXT UNIQUE, phone TEXT, company TEXT, use_case TEXT, visitor_id TEXT,
  ip TEXT, country TEXT, city TEXT, ua TEXT, device TEXT, os TEXT, browser TEXT, last_seen INTEGER, actions INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER, kind TEXT, visitor_id TEXT, tester_id TEXT, path TEXT, ip TEXT,
  country TEXT, city TEXT, device TEXT, os TEXT, browser TEXT, meta TEXT);
CREATE TABLE IF NOT EXISTS leads (
  id TEXT PRIMARY KEY, created INTEGER, name TEXT, company TEXT, email TEXT, phone TEXT, interest TEXT, message TEXT,
  visitor_id TEXT, ip TEXT, country TEXT, city TEXT, device TEXT, os TEXT, browser TEXT);
CREATE INDEX IF NOT EXISTS events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS events_tester ON events(tester_id, ts);
CREATE INDEX IF NOT EXISTS events_kind_ip ON events(kind, ip, ts);
CREATE INDEX IF NOT EXISTS leads_ip ON leads(ip, created);
CREATE INDEX IF NOT EXISTS testers_ip ON testers(ip, created);
