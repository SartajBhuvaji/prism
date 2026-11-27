# Amazon product reviews 2014: Beauty, Sports and Outdoors, Toys and Games

- Source: https://snap.stanford.edu/data/amazon/productGraph/ (McAuley et al.), files under
  `categoryFiles/`
- Version: the 2014 release, 5-core review files plus item metadata
- Licence: none stated. The page asks users to cite the data papers "if you use the data in any
  way". Common use is academic research. The reviews and metadata are Amazon content.
- Checked on: 2026-11-27

## Files

| Category | Reviews (5-core) | Metadata |
| --- | --- | --- |
| Beauty | `reviews_Beauty_5.json.gz` (44.8 MB) | `meta_Beauty.json.gz` (99.2 MB) |
| Sports and Outdoors | `reviews_Sports_and_Outdoors_5.json.gz` (68.3 MB) | `meta_Sports_and_Outdoors.json.gz` (183.1 MB) |
| Toys and Games | `reviews_Toys_and_Games_5.json.gz` (42.1 MB) | `meta_Toys_and_Games.json.gz` (145.0 MB) |

Sizes are the Content-Length the server reported. All six returned HTTP 200.

These are the categories TIGER and GRID evaluate on. GRID also links P5's preprocessed copy on
Google Drive; Prism builds its splits from the files above so the preprocessing is in the repo.

## Schema

To fill in when the loader is written.

## Statistics

To fill in from the loader output and compare against the published tables in TIGER and GRID.

## Splits

Leave-one-out per user, ordered by time: last item for test, second to last for validation, the
rest for training. To confirm against TIGER's description before relying on it.
