# https://cseweb.ucsd.edu/~jmcauley/datasets.html#steam_data

import polars as pl
import ast
rows = []

with open('data/UCSD-2011-2015/australian_user_reviews.json', 'r', encoding='utf-8') as f:
    for line in f:
        rows.append(ast.literal_eval(line))

users = pl.DataFrame(rows)

user_reviews = (
    users
    .explode("reviews",empty_as_null = True)
    .unnest("reviews")
)

rows = []
with open('data/UCSD-2011-2015/australian_users_items.json', 'r', encoding='utf-8') as f:
    for line in f:
        rows.append(ast.literal_eval(line))

items = pl.DataFrame(rows)

user_items = (
    items
    .explode("items",empty_as_null=True)
    .unnest("items")
)

user_reviews.write_csv("data/UCSD-steam/extracted/user_reviews.csv")
user_items.write_csv("data/UCSD-steam/extracted/user_items.csv")
