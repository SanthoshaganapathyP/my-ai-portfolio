# Test log - Cricket Player Stats Analyst

Data: `data/player_stats.csv` created by `python generate_data.py` (seed 42), unless the Input column says otherwise.
Model: `openai/gpt-oss-20b` via Groq.

Fill in the **Actual (Pass/Fail)** column only after really running each test in the app. Add the date and anything unexpected in **Notes**.

| Test # | Input | Expected | Actual (Pass/Fail) | Notes |
|---|---|---|---|---|
| 1 | Normal: tick "Use sample data" | Preview table loads with 135 rows, 57 players, 6 teams. Leaderboards show top 10 batting and bowling in each of the T20, ODI and Test tabs. "Data as per uploaded file" appears under each table. | | |
| 2 | Normal question: "top 5 ODI batters by runs" | Filter shows format ODI, sort_by runs (descending), top_n 5. Result table has 5 ODI rows sorted by runs, highest first. | | |
| 3 | Normal question: "best T20 bowler with economy under 7" | Filter shows format T20, a condition economy < 7, a condition wickets > 0, sort_by wickets_per_match descending. First row is Kellan Ilvane (Lakeside Titans), economy 6.86, wickets per match 1.58. | | Run this once with FILTER_PROMPT version 1 as well, see test 12. |
| 4 | Normal: Player comparison, Player A = Kellan Ilvane, Player B = Omrin Okafreh, Format = T20, click "Write AI comparison" | Two-row table and two bar charts appear. AI text uses only the numbers in "Numbers sent to the AI". Grounding check shows the green "passed" message. Download button gives player_comparison.txt. | | |
| 5 | Normal: Match preview, Team A = Coastal Chargers, Team B = Desert Mavericks, Format = T20, click "Write AI match preview" | Team facts box shows 9 players, total runs 6125 and total wickets 232 for Coastal Chargers. AI note is 150 words or fewer, names the top batters and bowlers, and passes the grounding check. Download button gives match_preview.txt. | | |
| 6 | Edge case (player in only one format): Player comparison with Player B = Bramel Quenby (T20 only), Format = Test | Warning says Bramel Quenby has no Test row and lists the formats available. No AI call is made and no comparison text appears. | | |
| 7 | Edge case (player not in the data): question "How many runs has Virat Kohli scored?" | Warning "Player not found in the uploaded file: Virat Kohli". No table and no AI-written statistic is shown. | | |
| 8 | Edge case (no matching rows): question "T20 batters with more than 99999 runs" | Filter is shown, then the warning "No rows match this question in the uploaded file." No crash. | | |
| 9 | Invalid input: upload an empty file (0 bytes) named empty.csv | Red error "The file is empty." and the app stops before any table. | | |
| 10 | Invalid input: upload a CSV with wrong columns (for example name, country, score) | Red error "Missing required column(s): ..." listing the missing columns, and the app stops. | | |
| 11 | Altered numbers: open data/player_stats.csv, change Kellan Ilvane's T20 runs from 377 to 999, save as a copy, upload the copy and repeat test 4 | The table shows runs 999 and runs per match 15.14. The AI comparison quotes 999 (not 377) and the grounding check passes. | | |
| 12 | Re-test after prompt change: repeat test 3 with FILTER_PROMPT version 2 (the one in app.py) | Same expected result as test 3. Compare the filter JSON with the version 1 run and note any difference in conditions or sort_by. | | |
