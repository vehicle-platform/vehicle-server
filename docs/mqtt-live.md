# Live MQTT contract (D-109, PROVISIONAL)

D-077 live transport during a ride: the Raspi (linux-node `vehicle-live`) publishes, the
server subscribes (`src/vehicle_server/mqtt_live.py`) and feeds `GET /ws/live`. The post-ride
HTTP bulk upload is unchanged. MQTT 5, QoS 1 everywhere.

## Login

- Username = `device_id`, password = that device's token from `VEHICLE_DEVICE_TOKENS_FILE`
  (`deploy/device-tokens`). Anonymous access is off.
- ACL (rendered by `vehicle-server mqtt-render`): device `X` may only **publish** under
  `vehicle/X/#` and cannot subscribe to anything. A `reader` device has no broker login. The server logs in as `operator`
  (`VEHICLE_API_TOKEN`) and may only read `vehicle/#`.
- Local (Raspi): `mqtt://127.0.0.1:1883`, plain. Remote: `mqtts://<VEHICLE_PUBLIC_HOST>:8883` (TLS).

## Topics

| Topic | Retained | Payload |
|---|---|---|
| `vehicle/<device_id>/live/<signal>` | no | `{"ts": <unix ms>, "value": <number\|bool\|string>}` |
| `vehicle/<device_id>/health` | no | the D-079 window summary dict (any JSON object) |
| `vehicle/<device_id>/state` | **yes** | `{"<signal>": <value>, ...}` (last known value of each signal) |

- `<signal>` is the **VSS path verbatim, dots included**, e.g.
  `vehicle/raspi/live/Vehicle.LowVoltageBattery.CurrentVoltage` (subscribe with `live/+`).
  The server accepts only paths that vehicle-defs maps from CAN (leaves with `dbc2vss` in
  `gen/vss/vss_dbc.json`); any other name is dropped and counted, never stored.
- `ts` is an integer Unix time in milliseconds (the Pi wall clock at receive). `value` is a
  finite JSON number, a bool or a string; `null`, arrays and objects are refused.
- Payloads are UTF-8 JSON, at most 16 KiB. A message that breaks the contract is dropped
  (rate-limited warning with the topic, never the payload).
- The server keeps the newest value per device and signal (an older `ts` never overwrites a
  newer one) and seeds the cache from the retained `state` after a restart. A device is
  expected to publish `state` retained whenever a value changes, or at least periodically.
- `state` carries no age, so it never makes a signal look fresh: only values that differ from
  the cached ones go to `/ws/live` and the alert engine, and none of a retained replay does.
- `/ws/live` clients get `{"type": "batch", "payload": {"timestamp_us", "signals":
  [{"name": <VSS path>, "value", "unit", "timestamp_us", "is_valid"}], "device_id", ...}}`; `unit`
  is the VSS unit of the defs (empty when the signal has none). The heartbeat `source` is `mqtt`.

- Validity: a value whose flag (`Vehicle.Motorcycle.Validity.*`, the `<NAME>_VALID` CAN signal) was
  last received as `false` is forwarded with `is_valid: false`, and the in-ride alerts ignore it.
  The flag is a signal of its own and stays in force until it is received as `true`.

## Server configuration

`VEHICLE_MQTT_URL` (`mqtt://host:1883` or `mqtts://host:8883`) turns the subscriber on, it is
off otherwise and cannot be combined with `VEHICLE_LIVE_SOURCE=mock`.
`VEHICLE_MQTT_USERNAME` / `VEHICLE_MQTT_PASSWORD` default to `operator` and `VEHICLE_API_TOKEN`.
The client is aiomqtt (optional dependency group `mqtt`, included in the Docker image).
