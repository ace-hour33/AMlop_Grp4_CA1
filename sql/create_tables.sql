CREATE DATABASE IF NOT EXISTS spbuy;
USE spbuy;

CREATE TABLE IF NOT EXISTS customers (
    country_code                        CHAR(2),
    customer_id                         CHAR(10),
    mobile_verified                     BOOLEAN NOT NULL,
    num_orders_last_50days              INT,
    num_cancelled_orders_last_50days    INT,
    num_refund_orders_last_50days       INT,
    total_payment_last_50days           DOUBLE,
    num_associated_customers            INT,
    first_order_datetime                DATETIME,
    PRIMARY KEY (country_code, customer_id)
);

CREATE TABLE IF NOT EXISTS orders (
    country_code        CHAR(2),
    order_id            CHAR(10),
    collect_type        VARCHAR(50) NOT NULL,
    payment_method      VARCHAR(50) NOT NULL,
    order_value         DOUBLE,
    num_items_ordered   INT NOT NULL,
    refund_value        DOUBLE,
    order_date          DATE NOT NULL,
    PRIMARY KEY (country_code, order_id)
);

CREATE TABLE IF NOT EXISTS labels (
    country_code    CHAR(2),
    order_id        CHAR(10),
    customer_id     CHAR(10) NOT NULL,
    is_fraud        BOOLEAN NOT NULL,
    PRIMARY KEY (country_code, order_id),
    FOREIGN KEY (country_code, order_id) REFERENCES orders(country_code, order_id),
    FOREIGN KEY (country_code, customer_id) REFERENCES customers(country_code, customer_id)
);