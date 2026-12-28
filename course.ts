// הגדרות הקורס: הקובץ היחיד שחובה לערוך בקורס חדש. כל השאר (עיצוב, רכיבים,
// פריסה) מגיע מריפו הבסיס, mta-notes/course-kit, שנמשך ל-.theme/ בכל בנייה.

import { createSite } from "./theme/site"

const repository = "mta-notes/deep-learning"

const site = await createSite({
  name: "למידה עמוקה",
  repository,
  baseUrl: "mta-notes.github.io/deep-learning",
  // מוח עם מעגלים, על סגול.
  icon: "brain-circuit",
  color: "#7e22ce",

  hero: {
    lead: "מהנוירון של רוזנבלט, דרך מודל הלמידה ועניין הייצוג, אימון מודלים ב-Fastai ומימוש Gradient Descent מאפס, PyTorch מבפנים ורשתות קונבולוציה, מערכות המלצה וסינון שיתופי, ועד רגולריזציה ואופטימיזציה של רשתות עמוקות. כל המושגים, עם קישורים ביניהם.",
  },
})

export default site.config
export const layout = site.layout
