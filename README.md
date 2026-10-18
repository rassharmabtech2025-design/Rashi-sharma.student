# SmartPark — Intelligent Parking & Vehicle Safety System

SmartPark is a standalone browser prototype for parking occupancy and vehicle-safety workflows. It has no build step, backend, package installation, or internet connection requirement.

Author: Rashi Sharma, a curious learner

## Share and run on another PC

Send the `SmartPark-demo.zip` file, extract it on the other PC, then open `index.html` in a modern browser. Keep `index.html`, `style.css`, and `app.js` together in the extracted folder. The dashboard is a front-end simulation: parking states, sensor readings, location, and alerts are demo data held in the page only.

To make a fresh shareable ZIP from the project folder in Windows PowerShell:

```powershell
Compress-Archive -Path index.html, style.css, app.js, README.md -DestinationPath SmartPark-demo.zip -Force
```

## Prototype features

- Twenty sample spaces across three zones, with availability counts, a zone filter, and a suggested route to an available space.
- An illustrative availability outlook based on the sample occupancy. The estimate is not guaranteed.
- A manually adjustable preliminary alcohol sensor reading with a clearly labeled example threshold and warning workflow.
- Simulated smoke/fire zone alerts, vibration events for sample vehicles, and an impact workflow with confirm/dismiss actions.
- An activity log showing events generated during the current page session.

## Safety and integration limits

- No hardware sensor, vehicle, GPS, messaging service, emergency contact, or emergency service is connected or controlled.
- The emergency contact and Zone B location are demonstration values. Confirming a demo SOS only updates the page and activity log; it does not send a message.
- MQ-3 readings are not a legally reliable breathalyzer, and MQ-2 is not a certified fire-alarm replacement. Do not use these prototype sensors as substitutes for certified equipment.
- An actual deployment would need appropriately certified and calibrated hardware, secure device-to-server communication, privacy and consent controls, operational fail-safes, and authorized emergency-service integrations.
