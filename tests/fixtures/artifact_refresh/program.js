const records = window.ARTIFACT_DATA["data-6c3d150e42c0"]["records"];
const latest = records[records.length - 1];
const target = 2500;
const remaining = target - latest.running;

await CoworkPage({
  title: "Cowork daily turns",
  lang: "en",
  subtitle: `Updated ${latest.day}`,
  overview: {
    lead: {
      text: "Running turns on the latest reported day",
      value: latest.running,
      detail: latest.day
    },
    metrics: [
      { label: "Target", value: target, unit: "turns" },
      { label: "Turns remaining to target", value: remaining, unit: "turns" }
    ]
  },
  sections: [
    {
      type: "chart",
      title: "Running turns by day",
      caption: "Daily running totals from daily_turns.csv.",
      option: {
        xAxis: { type: "category", name: "Day", data: records.map(row => row.day) },
        yAxis: { type: "value", name: "Running turns" },
        series: [{
          name: "Running turns",
          type: "bar",
          data: records.map(row => row.running)
        }]
      }
    },
    {
      type: "table",
      title: "Daily running turns",
      columns: [
        { key: "day", label: "Day" },
        { key: "running", label: "Running turns", unit: "turns" }
      ],
      rows: records
    }
  ]
});