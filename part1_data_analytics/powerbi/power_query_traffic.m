// =====================================================================
// Power Query (M) for the Traffic Intelligence dashboard (Task 4.1)
// Home > Transform data > Advanced Editor > paste this query.
// Change CsvPath to where Metro_Interstate_Traffic_Volume.csv sits on your PC
// (the dashboard was built with C:\Users\<you>\Downloads\Metro_Interstate_Traffic_Volume.csv).
// Note: Power BI's auto-detected types read rain_1h as a whole number, which would truncate
// rainfall decimals, so every type is set explicitly here.
// =====================================================================
let
    CsvPath = "C:\Users\YOU\smart-city-traffic-capstone\data\raw\Metro_Interstate_Traffic_Volume.csv",

    // 1. Import: comma-delimited, UTF-8, header row
    Source = Csv.Document(File.Contents(CsvPath), [Delimiter = ",", Columns = 9, Encoding = 65001, QuoteStyle = QuoteStyle.None]),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),

    // 2. Data types: check every column has an appropriate type
    ChangedTypes = Table.TransformColumnTypes(PromotedHeaders, {
        {"holiday", type text}, {"temp", type number}, {"rain_1h", type number},
        {"snow_1h", type number}, {"clouds_all", Int64.Type}, {"weather_main", type text},
        {"weather_description", type text}, {"date_time", type datetime}, {"traffic_volume", Int64.Type}},
        "en-US"),

    // 3. Missing values: the file stores missing holidays as the text "None"
    HolidayNull = Table.ReplaceValue(ChangedTypes, "None", null, Replacer.ReplaceValue, {"holiday"}),

    // 4. Impossible values: 0 Kelvin temperatures (10 rows) -> null so they do not distort averages
    TempNull = Table.TransformColumns(HolidayNull, {{"temp", each if _ <= 0 then null else _, type number}}),

    // 5. Standardise inconsistent text ("Sky is Clear" vs "sky is clear", "SQUALLS")
    CleanText = Table.TransformColumns(TempNull, {{"weather_description", Text.Lower, type text}, {"weather_main", Text.Proper, type text}}),

    // 6. Derived columns
    AddDate        = Table.AddColumn(CleanText, "Date", each DateTime.Date([date_time]), type date),
    AddYear        = Table.AddColumn(AddDate, "Year", each Date.Year([date_time]), Int64.Type),
    AddHour        = Table.AddColumn(AddYear, "Hour", each Time.Hour([date_time]), Int64.Type),
    AddDayName     = Table.AddColumn(AddHour, "Day Name", each Date.DayOfWeekName([date_time], "en-US"), type text),
    AddDayType     = Table.AddColumn(AddDayName, "Day Type", each if Date.DayOfWeek([date_time], Day.Monday) >= 5 then "Weekend" else "Weekday", type text),
    AddTempC       = Table.AddColumn(AddDayType, "Temperature (C)", each if [temp] = null then null else Number.Round([temp] - 273.15, 2), type number),
    AddCategory    = Table.AddColumn(AddTempC, "Traffic Category",
                        each if [traffic_volume] < 4500 then "Low"
                             else if [traffic_volume] <= 5500 then "Medium"
                             else "High", type text),
    AddCategoryOrd = Table.AddColumn(AddCategory, "Traffic Category Order",
                        each if [Traffic Category] = "Low" then 1 else if [Traffic Category] = "Medium" then 2 else 3, Int64.Type)
in
    AddCategoryOrd
