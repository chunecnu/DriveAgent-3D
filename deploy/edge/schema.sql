CREATE TABLE IF NOT EXISTS reservations (
 id TEXT PRIMARY KEY, month TEXT NOT NULL, ip TEXT NOT NULL, ts INTEGER NOT NULL,
 reserved INTEGER NOT NULL CHECK(reserved>0), charged INTEGER CHECK(charged>=0)
);
CREATE INDEX IF NOT EXISTS active_month ON reservations(month);
CREATE INDEX IF NOT EXISTS recent_requests ON reservations(ip,ts);
CREATE TABLE IF NOT EXISTS balance(month TEXT PRIMARY KEY, used INTEGER NOT NULL DEFAULT 0);
CREATE TRIGGER IF NOT EXISTS charge_cap BEFORE INSERT ON reservations
WHEN coalesce((SELECT used FROM balance WHERE month=NEW.month),0)+NEW.reserved>50000000000
BEGIN SELECT RAISE(ABORT,'monthly_cap'); END;
CREATE TRIGGER IF NOT EXISTS book AFTER INSERT ON reservations
BEGIN
 INSERT INTO balance(month,used) VALUES(NEW.month,NEW.reserved)
 ON CONFLICT(month) DO UPDATE SET used=used+NEW.reserved;
END;
CREATE TRIGGER IF NOT EXISTS settle AFTER UPDATE OF charged ON reservations
WHEN OLD.charged IS NULL AND NEW.charged IS NOT NULL
BEGIN
 UPDATE balance SET used=used-OLD.reserved+NEW.charged WHERE month=OLD.month;
END;
