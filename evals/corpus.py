"""The evaluation corpus: ten fictional documents, generated as PDFs with reportlab.

The documents are invented on purpose: an LLM can't answer from what it memorised in
training, so a correct answer has to come from retrieval. Four documents hold the
answers; six distractors cover the same companies and topics with different facts.
PDFs are generated (not committed) and built with ``invariant=1``, so the bytes and
hashes are reproducible.
"""

from __future__ import annotations

from pathlib import Path

# filename -> title, pages; each page is a list of paragraphs.
DOCUMENTS: dict[str, tuple[str, list[list[str]]]] = {
    "northwind_handbook.pdf": (
        "Northwind Robotics Employee Handbook (2025 edition)",
        [
            [
                "Welcome to Northwind Robotics. This handbook explains how we work together, "
                "what you can expect from the company and what the company expects from you. "
                "It applies to all employees in the Rotterdam and Lyon offices.",
                "Working hours. Core hours are 10:00 to 15:00 local time. Outside core hours "
                "employees may arrange their schedule freely, as long as their team can reach "
                "them during core hours. Meetings should not be scheduled outside core hours.",
                "Probation. New employees complete a probation period of 90 days, with a "
                "check-in meeting with their manager at day 30 and day 60. Either side can end "
                "the contract during probation with one week of notice.",
                "Onboarding. Every new hire is paired with an onboarding buddy from a "
                "different team for their first eight weeks. The buddy answers practical "
                "questions and introduces the new hire to colleagues across the company.",
            ],
            [
                "Annual leave. Full-time employees receive 27 days of paid annual leave per "
                "calendar year, in addition to public holidays. Part-time employees receive "
                "leave in proportion to their contracted hours. Leave requests are made in the "
                "HR portal at least two weeks in advance for absences longer than three days.",
                "Carry-over. Up to 5 unused leave days can be carried over into the next year; "
                "carried-over days expire on 31 March. Days beyond that limit are lost unless "
                "your manager agreed in writing that business needs prevented you from taking "
                "them.",
                "Sick leave. Employees must notify their manager before 09:30 on the first day "
                "of illness. A medical certificate is required for absences longer than three "
                "consecutive working days. Sick leave does not reduce annual leave.",
                "Parental leave. Parental leave is 20 weeks at full pay for the primary "
                "caregiver and 8 weeks at full pay for the secondary caregiver. It can be "
                "taken in up to three separate blocks within the child's first year.",
            ],
            [
                "Remote work. Employees may work remotely up to three days per week. Teams "
                "agree on at least one shared office day, which is Tuesday for most "
                "engineering teams. Customer-facing roles may have different arrangements.",
                "Home office. A one-time home office allowance of 600 EUR is available after "
                "the probation period, for a desk, chair, monitor or similar equipment. "
                "Receipts are submitted like any other expense claim.",
                "Equipment. Company laptops are replaced every four years. Lost or stolen "
                "equipment must be reported to the IT service desk within 24 hours. Personal "
                "devices may not be used to store customer data.",
                "Working abroad. Working from another country is allowed for up to 20 working "
                "days per year and requires approval from HR at least two weeks in advance, "
                "because of tax and insurance rules.",
            ],
            [
                "Expenses. Expense claims must be submitted within 30 days of the purchase, "
                "with receipts, through the Ledgerly app. Claims are reimbursed with the next "
                "monthly salary payment once a manager has approved them.",
                "Travel. Train travel is preferred for trips under 600 km. Flights in economy "
                "class are allowed for longer trips; business class requires director approval "
                "and is only allowed for flights over 8 hours.",
                "Meals and hotels. The daily meal allowance on business trips is 45 EUR within "
                "the EU and 60 EUR elsewhere. Hotel bookings up to 160 EUR per night are "
                "approved automatically; more expensive hotels need approval from your manager "
                "before booking.",
            ],
            [
                "Security. Passwords must be at least 14 characters long and are stored in the "
                "company password manager. Two-factor authentication is mandatory for all "
                "accounts. Never share a password, not even with the IT team.",
                "Incidents. Security incidents, including phishing emails, are reported in the "
                "#sec-help chat channel or to the security team by phone. Reporting quickly "
                "matters more than being sure that something is an incident.",
                "Learning. Each employee has an annual learning budget of 1,500 EUR, which can "
                "be used for courses, conferences and books. Unused budget does not carry over.",
                "Conduct. Harassment and discrimination are never tolerated. Concerns can be "
                "raised with a manager, with HR, or through a confidential hotline run by an "
                "external provider.",
            ],
        ],
    ),
    "aquila_x2_manual.pdf": (
        "Aquila X2 Drone - User Manual",
        [
            [
                "Overview. The Aquila X2 is a foldable camera drone for aerial photography. "
                "The Aquila X2 weighs 895 g including battery and propellers. Maximum flight "
                "time is 34 minutes in calm conditions with a fully charged battery.",
                "Performance. Maximum horizontal speed is 68 km/h in Sport mode. Do not fly in "
                "wind speeds above 38 km/h. The operating temperature range is -10 to 40 "
                "degrees Celsius.",
                "Camera. The camera has a 1-inch sensor recording 5.1K video at up to 50 frames "
                "per second, and 20 megapixel photos. The three-axis gimbal keeps the image "
                "stable in flight.",
            ],
            [
                "Battery. The intelligent flight battery has a capacity of 5,000 mAh. A full "
                "charge takes about 75 minutes with the included 100 W charger. The battery "
                "level is shown by four LEDs on the side of the battery.",
                "Storage. For storage longer than 10 days, the battery automatically discharges "
                "itself to 60% to protect the cells. Store batteries in a cool, dry place away "
                "from direct sunlight.",
                "Charging safety. Never charge a battery whose temperature is below 5 degrees "
                "or above 40 degrees Celsius. Let a battery cool down after flight before "
                "charging it.",
                "Low battery. The drone returns home automatically when the battery falls to "
                "20%, and lands where it is at 10%. You can cancel the return in the app, but "
                "not the landing.",
            ],
            [
                "Flight modes. Cine mode limits speed to 18 km/h for smooth footage. Normal "
                "mode allows up to 50 km/h. Sport mode allows the full speed of 68 km/h.",
                "Obstacle sensing. Obstacle sensing works in all directions except in Sport "
                "mode, where it is disabled. Fly with extra care in Sport mode.",
                "Return to home. Return-to-Home altitude can be set between 20 and 120 m; the "
                "default is 60 m. Set it higher than the tallest obstacle around you.",
                "Altitude limit. Maximum altitude is limited to 120 m above takeoff by default, "
                "following the rules in most countries.",
            ],
            [
                "Error codes. The app shows an error code when the drone detects a problem.",
                "E-104: compass interference. Move away from metal structures and recalibrate "
                "the compass.",
                "E-214: propeller imbalance detected. Replace the damaged propeller; never fly "
                "with chipped propellers.",
                "E-305: battery cell voltage difference too high. Stop using the battery and "
                "contact support.",
                "E-412: GPS signal weak. Wait for at least 10 satellites before takeoff.",
                "E-520: gimbal motor overload. Remove the gimbal cover before powering on.",
            ],
            [
                "Maintenance. Propellers should be replaced after 200 hours of flight or "
                "immediately if damaged. Clean the sensors with a soft cloth.",
                "Firmware. Firmware updates are installed through the Aquila Fly app; keep the "
                "battery above 50% while updating and do not turn off the drone.",
                "Warranty. The drone body is covered by a 2-year limited warranty; batteries "
                "and propellers are covered for 6 months. Water damage and crashes are not "
                "covered by the standard warranty but are covered by the optional CarePlus "
                "plan, which allows two replacements within one year.",
            ],
        ],
    ),
    "lakeside_coffee_study.pdf": (
        "Afternoon Coffee and Sleep: The Lakeside Study",
        [
            [
                "Abstract. We followed 212 adults aged 22 to 64 for six weeks to measure how "
                "caffeine taken in the afternoon affects sleep.",
                "Methods. Participants were randomly assigned to drink either 200 mg of "
                "caffeine or a decaffeinated placebo at 15:00 each day. Neither participants "
                "nor researchers knew who received which drink.",
                "Measurement. Sleep was measured with wrist-worn actigraphy devices and a daily "
                "sleep diary. The study took place in Lakeside, Minnesota, between February and "
                "April 2024.",
                "Funding. The study was funded by the Northern Sleep Foundation; the funders "
                "had no role in the analysis or in the decision to publish.",
            ],
            [
                "Results. Afternoon caffeine delayed sleep onset by an average of 23 minutes "
                "compared to placebo. Total sleep time fell by 41 minutes on average, while "
                "participants' self-rated sleep quality changed only slightly.",
                "Subgroups. The effect was strongest in participants who reported drinking "
                "fewer than two cups of coffee per day before the study, and weakest in heavy "
                "coffee drinkers.",
                "Dropout. Nineteen participants (9%) dropped out, mostly because of scheduling "
                "conflicts. Their characteristics did not differ from those who completed the "
                "study.",
            ],
            [
                "Discussion. Participants underestimated the effect: most believed their sleep "
                "had not changed, even when the devices recorded a clear loss of sleep.",
                "Limitations. The sample was mostly office workers, and the study did not "
                "measure caffeine metabolism genes such as CYP1A2, which may explain why some "
                "people are more sensitive than others.",
                "Recommendation. We suggest avoiding caffeine for at least eight hours before "
                "bedtime. A follow-up study with shift workers is planned for 2026.",
            ],
        ],
    ),
    "meridian_transit_report.pdf": (
        "Meridian City Transit - Annual Report 2025",
        [
            [
                "Highlights. Total ridership reached 184.6 million trips in 2025, up 7.2% from "
                "2024. The Green Line extension to Harbor Point opened on 14 June 2025, adding "
                "four stations.",
                "Reliability. On-time performance for buses was 88.4%, and 96.1% for the "
                "metro. Most bus delays were caused by road works in the city centre.",
            ],
            [
                "Finances. The operating budget was 1.12 billion; fare revenue covered 38% of "
                "operating costs. The rest was funded by the city and the regional government.",
                "Fares. The standard single fare remained 2.40; the monthly pass increased from "
                "72 to 76. Free travel for children under 12 was introduced in September 2025.",
            ],
            [
                "Fleet. By the end of 2025, 312 of the 940 buses in the fleet were "
                "battery-electric. The agency aims for a fully zero-emission bus fleet by 2032.",
                "Depots. The bus depot in Eastgate was converted to electric charging, with 120 "
                "chargers. Two more depots will follow in 2026 and 2027.",
            ],
            [
                "Customers. The customer satisfaction score was 7.4 out of 10, up from 7.1 the "
                "year before. The most common complaint category was crowding at peak hours, "
                "followed by elevator outages.",
                "Safety. Reported safety incidents per million trips fell from 3.9 to 3.2, "
                "helped by more staff on platforms in the evening.",
            ],
        ],
    ),
    # --- Distractors: same companies and topics, different facts. They make retrieval
    # realistic: several passages look relevant, and some contain near-miss numbers.
    "northwind_it_security_policy.pdf": (
        "Northwind Robotics IT and Security Policy",
        [
            [
                "Scope. This policy applies to every device, account and system used for "
                "Northwind Robotics work, including contractors' laptops. The IT service desk "
                "owns this policy and reviews it every year.",
                "Passphrases. We recommend passphrases of four or more random words instead of "
                "complex passwords. Passwords do not expire on a schedule; they are changed "
                "only when there is a reason to believe they were exposed.",
                "Administrator accounts. Administrators use a separate account for "
                "administrative work and sign in with a hardware security key. Administrator "
                "access is reviewed every six months and removed when no longer needed.",
            ],
            [
                "Laptops. All company laptops use full-disk encryption and lock automatically "
                "after five minutes without activity. Repairs are handled by the IT service "
                "desk; do not take a company laptop to an outside repair shop.",
                "Software. Only software from the company software catalogue may be installed. "
                "Requests for new tools go through the IT service desk and are usually "
                "answered within three working days.",
                "Network. When working outside the office, connect through the company VPN "
                "before opening internal systems. Public Wi-Fi may be used only with the VPN "
                "switched on.",
            ],
            [
                "Data classification. Information is classified as public, internal, "
                "confidential or restricted. Customer data and source code are confidential. "
                "Restricted data, such as salary records, is only stored in approved systems.",
                "Sharing. Confidential files are shared with named people, never with a "
                "public link. Files shared outside the company expire after 30 days unless "
                "the owner renews them.",
                "Backups. Company systems are backed up every night and backups are kept for "
                "90 days. Files stored only on a laptop are not backed up.",
            ],
            [
                "Phishing simulations. The security team sends simulated phishing emails every "
                "quarter. Employees who click a simulated link get a short training module; "
                "nobody is punished for clicking.",
                "Incident severity. Incidents are rated from SEV-1 (customer data exposed) to "
                "SEV-4 (no impact). A SEV-1 incident is reported to management within one "
                "hour and to affected customers within 72 hours.",
                "Leaving the company. Accounts are disabled on the last working day and all "
                "equipment is returned to the IT service desk within five working days.",
            ],
        ],
    ),
    "northwind_benefits_overview.pdf": (
        "Northwind Robotics Benefits Overview",
        [
            [
                "Pension. Northwind Robotics contributes 6% of the gross salary to the "
                "company pension plan. Employees can add up to 4% themselves, and the company "
                "matches half of the employee contribution.",
                "Salary reviews. Salaries are reviewed once a year in April, based on the "
                "yearly performance conversation and market data. Changes take effect from "
                "the May payroll.",
                "Health insurance. The company pays for the basic health insurance package "
                "for every employee. Employees can buy supplementary packages at a group "
                "discount through the HR portal.",
            ],
            [
                "Commuting. Employees who travel to the office receive a commuting allowance "
                "of 0.23 EUR per kilometre, up to 214 days per year. Employees who travel by "
                "public transport can instead have their season ticket paid in full.",
                "Bike lease. Employees can lease a bicycle or e-bike through the company for "
                "three years. The monthly lease is deducted from the gross salary, which "
                "lowers the tax paid.",
                "Sports. The company pays half of a gym or sports club membership, up to 30 "
                "EUR per month.",
            ],
            [
                "Referral bonus. Employees who refer a candidate who is hired receive a "
                "referral bonus of 2,000 EUR after the new colleague has completed probation.",
                "Volunteering. Every employee may spend one paid working day per year "
                "volunteering for a charity of their choice.",
                "Sabbatical. After five years of service, employees can take an unpaid "
                "sabbatical of up to three months. Their role is kept open during the "
                "sabbatical.",
            ],
            [
                "Anniversaries. Employees receive an extra day off at their fifth and tenth "
                "work anniversaries, in addition to the regular annual leave.",
                "Phone. Employees whose role requires being reachable outside office hours "
                "receive a company phone or a monthly phone allowance of 25 EUR.",
                "Questions about benefits can be sent to the HR team through the HR portal; "
                "the HR team answers within two working days.",
            ],
        ],
    ),
    "aquila_fly_app_guide.pdf": (
        "Aquila Fly App - User Guide",
        [
            [
                "Pairing. Open the Aquila Fly app, turn on the remote controller and the "
                "drone, and follow the pairing steps on screen. A drone can be paired with one "
                "controller at a time.",
                "Account. An Aquila account is needed to activate a new drone. Flight logs are "
                "saved on the phone and, if you choose to, synced to your account.",
                "Home screen. The home screen shows the camera view, battery level, satellite "
                "count and the current flight mode. Tap the mode name to switch between Cine, "
                "Normal and Sport.",
            ],
            [
                "Battery warnings. The app shows a low-battery warning at 30% by default. The "
                "warning level can be changed in Settings > Battery between 15% and 50%. "
                "Changing the warning does not change when the drone itself returns home.",
                "Battery health. The battery page shows the number of charge cycles and the "
                "health of each cell. Replace batteries that show a cell warning.",
                "Return to home. The return altitude and the action after signal loss are set "
                "in Settings > Safety. The app recommends checking these before every flight "
                "in a new area.",
            ],
            [
                "QuickShots. QuickShots are automatic camera moves: Dronie flies backwards and "
                "upwards, Orbit circles around a subject, and Helix spirals upwards around it. "
                "QuickShots stop automatically if an obstacle is detected.",
                "Photo formats. Photos can be saved as JPEG or as JPEG plus RAW. Videos are "
                "saved as H.264 or H.265; H.265 files are smaller but need a newer phone to "
                "edit.",
                "Sharing. Photos and videos can be downloaded to the phone over Wi-Fi from the "
                "drone at up to 30 MB/s and shared directly from the app.",
            ],
            [
                "No-fly zones. The app shows airports and other restricted areas on the map. "
                "Inside a restricted zone the drone will not take off; some zones can be "
                "unlocked with a verified account.",
                "Updates. When an update is available, a banner appears on the home screen. "
                "Updates for the drone, controller and batteries are installed together and "
                "take about 15 minutes.",
                "Troubleshooting. If the app cannot connect, restart the controller, check "
                "that the cable is connected to the phone, and close other apps that use the "
                "camera.",
            ],
        ],
    ),
    "aquila_x2_quick_start.pdf": (
        "Aquila X2 - Quick Start Guide",
        [
            [
                "In the box: the Aquila X2 drone, one intelligent flight battery, a remote "
                "controller, a charger with cable, three pairs of spare propellers and a "
                "gimbal cover.",
                "Step 1: Charge. Charge the flight battery and the remote controller fully "
                "before the first flight. New batteries are shipped in storage mode and must "
                "be charged to wake them up.",
                "Step 2: Unfold. Unfold the front arms first, then the rear arms. Remove the "
                "gimbal cover before turning the drone on.",
            ],
            [
                "Step 3: Propellers. Propellers with grey marks go on the motors with grey "
                "marks; unmarked propellers go on unmarked motors. Press down and turn until "
                "they lock.",
                "Step 4: Connect. Install the Aquila Fly app, connect your phone to the "
                "remote controller and activate the drone with your Aquila account.",
                "Step 5: Calibrate. Calibrate the compass before the first flight and whenever "
                "the app asks for it, away from cars, buildings and other metal.",
            ],
            [
                "Before each flight: check the propellers for damage, make sure the battery "
                "is firmly in place, and wait until the app shows that the home point has been "
                "recorded.",
                "Takeoff. Push both sticks down and inwards to start the motors, then push the "
                "left stick up slowly. Or tap the takeoff button in the app; the drone climbs "
                "to 1.2 m and hovers.",
                "Landing. Pull the left stick down until the drone lands, and hold it down for "
                "three seconds to stop the motors.",
            ],
        ],
    ),
    "sleep_hygiene_leaflet.pdf": (
        "Sleeping Well - Patient Information Leaflet",
        [
            [
                "This leaflet from the Riverside Sleep Clinic gives general advice for adults "
                "who have trouble sleeping. It does not replace advice from your own doctor.",
                "How much sleep. Most adults need between seven and nine hours of sleep per "
                "night. Needing more or less than this now and then is normal.",
                "Regular times. Go to bed and get up at the same time every day, including at "
                "weekends. A regular wake-up time is the most important part.",
            ],
            [
                "Caffeine. Coffee, tea, cola and energy drinks contain caffeine. We advise "
                "having no caffeine after lunch, or at least six hours before going to bed. "
                "Decaffeinated coffee still contains a little caffeine.",
                "Alcohol. Alcohol can help you fall asleep but makes sleep lighter and more "
                "broken in the second half of the night.",
                "Naps. If you nap, keep it shorter than 30 minutes and before 15:00, so that "
                "it does not make it harder to fall asleep at night.",
            ],
            [
                "Screens. Stop using phones, tablets and computers about an hour before bed. "
                "Keep the bedroom dark, quiet and cool, around 18 degrees Celsius.",
                "If you cannot sleep. If you lie awake for more than about 20 minutes, get up, "
                "do something calm in dim light, and go back to bed when you feel sleepy.",
                "Treatment. Cognitive behavioural therapy for insomnia (CBT-I) is the "
                "recommended first treatment for long-term sleep problems. It usually takes "
                "six to eight sessions.",
            ],
            [
                "When to see a doctor. See your doctor if poor sleep lasts longer than three "
                "months, if you snore loudly and stop breathing during sleep, or if you fall "
                "asleep during the day without wanting to.",
                "Sleep diary. Keeping a sleep diary for two weeks before your appointment "
                "helps your doctor understand your sleep pattern.",
            ],
        ],
    ),
    "meridian_budget_2026.pdf": (
        "Meridian City Transit - Budget Proposal 2026",
        [
            [
                "Summary. This proposal sets out the operating and capital budget for 2026 for "
                "approval by the transit board. It assumes ridership of 190 million trips, "
                "continuing the growth seen in recent years.",
                "Operating budget. The proposed operating budget for 2026 is 1.19 billion, an "
                "increase of about 6%, mainly because of higher wages and energy costs.",
            ],
            [
                "Fares. The board is asked to approve a new standard single fare of 2.60 from "
                "March 2026, and a monthly pass of 79. Free travel for children would continue "
                "unchanged.",
                "Discounts. A new discounted pass for people on low incomes is proposed at 38 "
                "per month, funded by the city.",
            ],
            [
                "Capital projects. The proposal includes the purchase of 150 more "
                "battery-electric buses and new signalling for the Blue Line, which will "
                "allow a train every 2 minutes at peak hours instead of every 3 minutes.",
                "Depots. Electric charging will be installed at the Northfield depot in 2026 "
                "and at the Westbank depot in 2027.",
            ],
            [
                "Network. A night bus network with eight lines is proposed for Friday and "
                "Saturday nights, starting in October 2026.",
                "Accessibility. Every metro station will have at least one working elevator "
                "and step-free access by 2028; replacing old elevators is the main item in "
                "the accessibility budget.",
            ],
        ],
    ),
}


def build_corpus(directory: Path) -> list[Path]:
    """Write the corpus PDFs into ``directory`` (one PDF page per page above)."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate

    styles = getSampleStyleSheet()
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for filename, (title, pages) in DOCUMENTS.items():
        story: list = [Paragraph(title, styles["Title"])]
        for i, paragraphs in enumerate(pages):
            if i:
                story.append(PageBreak())
            story += [Paragraph(text, styles["BodyText"]) for text in paragraphs]
        path = directory / filename
        SimpleDocTemplate(str(path), pagesize=A4, title=title, invariant=1).build(story)
        paths.append(path)
    return paths
