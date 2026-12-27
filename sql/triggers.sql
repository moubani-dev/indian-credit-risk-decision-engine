CREATE TRIGGER IF NOT EXISTS trg_fact_loans_update_audit
AFTER UPDATE ON fact_loans
FOR EACH ROW
BEGIN
    INSERT INTO audit_log (
        table_name,
        record_id,
        operation,
        old_values,
        new_values
    )
    VALUES (
        'fact_loans',
        OLD.loan_id,
        'UPDATE',
        json_object(
            'disbursed_amount', OLD.disbursed_amount,
            'ltv', OLD.ltv,
            'loan_default', OLD.loan_default
        ),
        json_object(
            'disbursed_amount', NEW.disbursed_amount,
            'ltv', NEW.ltv,
            'loan_default', NEW.loan_default
        )
    );
END;
