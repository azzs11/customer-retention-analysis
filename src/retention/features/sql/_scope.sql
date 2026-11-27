-- Every feature query reads only this view: lines strictly before the cutoff.
CREATE OR REPLACE TEMP TABLE tx_before AS
SELECT * FROM tx WHERE invoice_ts < $cutoff;
