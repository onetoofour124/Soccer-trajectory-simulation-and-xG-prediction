from statsbombpy import sb

comps = sb.competitions()
print(comps[["competition_id", "season_id", "competition_name", "season_name"]].head(20))
matches = sb.matches(competition_id=43, season_id=3)   # example ids
print(matches[["match_id", "home_team", "away_team", "match_date"]].head())