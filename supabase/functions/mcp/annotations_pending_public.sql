-- Public, privacy-safe view over annotations_pending for the MCP server.
-- Deliberately excludes `comment` (free text) and `original` (raw snapshot).
-- Re-running this (create or replace) is safe at any time: nothing else
-- depends on this view yet. Re-run it after replacing public.detections (a view stays bound to the old table).

create or replace view public.annotations_pending_public as
select
  ap.created_at,
  ap.action,
  ap.target_id,
  ap.geometry,                -- GeoJSON Polygon, only populated for action='add'
  d.dpt as target_dpt,        -- département of the existing detection being modified/deleted
  d.insee as target_insee
from public.annotations_pending ap
left join public.detections d
  on d.array_id = ap.target_id   -- 2027.01: target_id holds the array_id (was the integer row id up to 2026.07)
order by ap.created_at desc;

grant select on public.annotations_pending_public to anon;
