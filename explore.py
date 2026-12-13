from data import OUT, pl

for split in ('train', 'test'):
    f = pl.read_parquet(OUT / f'{split}.parquet')
    print(split, f.shape, 'missing', f.null_count().to_dicts())
    print('unique', f.select(pl.col('item_id', 'query', 'category', 'location_id', 'title').n_unique()).to_dicts())
    assert f.n_unique(['search_id', 'item_id']) == len(f)
    print('sorted', f['search_id'].is_sorted())
    stats = [pl.len().alias('n'), pl.col('day').first(), pl.col('pctr').max().alias('pmax'),
             pl.col('user_history_present').first().alias('history'), pl.col('location_id').n_unique().alias('locations')]
    if split == 'train':
        stats += [pl.col('target').max().alias('mx'), (pl.col('target') > 0).sum().alias('pos')]
        print(f.group_by('target').agg(pl.len(), pl.col('pctr','user_item_views_7d').mean()))
    g = f.group_by('search_id').agg(*stats)
    print(g.select(pl.exclude('search_id')).describe())
    agg = [pl.len(), pl.col('n').sum(), pl.col('history', 'pmax', 'locations').mean()]
    if split == 'train':
        agg += [(pl.col('mx') > 0).sum().alias('active'), (pl.col('mx') == 3).sum().alias('contact'), pl.col('pos').mean()]
    print(g.group_by('day').agg(*agg).sort('day').rows())
    print(f.group_by('day').agg(pl.col('user_item_hours_since_view','user_logcat_hours_since_view').min(),
                                pl.col('user_item_views_7d').mean()).sort('day').rows())
    del f
