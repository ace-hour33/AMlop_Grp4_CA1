import pandas as pd


def fetch_training_data(conn, limit=None):
    """Retrieve joined customer, order and fraud-label data from RDS."""

    query = """
        SELECT
            l.country_code,
            l.order_id,
            l.customer_id,
            l.is_fraud,
            o.collect_type,
            o.payment_method,
            o.order_value,
            o.num_items_ordered,
            o.refund_value,
            o.order_date,
            c.mobile_verified,
            c.num_orders_last_50days,
            c.num_cancelled_orders_last_50days,
            c.num_refund_orders_last_50days,
            c.total_payment_last_50days,
            c.num_associated_customers,
            c.first_order_datetime
        FROM labels AS l
        JOIN orders AS o
          ON l.country_code = o.country_code
         AND l.order_id = o.order_id
        JOIN customers AS c
          ON l.country_code = c.country_code
         AND l.customer_id = c.customer_id
    """

    if limit is not None:
        if not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        query += " LIMIT %s"

    with conn.cursor() as cur:
        cur.execute(query, (limit,) if limit is not None else ())
        columns = [column[0] for column in cur.description]
        rows = cur.fetchall()

    data = pd.DataFrame.from_records(rows, columns=columns)

    data["order_date"] = pd.to_datetime(data["order_date"])
    data["first_order_datetime"] = pd.to_datetime(
        data["first_order_datetime"]
    )

    return data