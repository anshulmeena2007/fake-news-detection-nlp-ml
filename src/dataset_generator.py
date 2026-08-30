"""Curated Dataset Generator for Fake News Detection.

Generates a balanced, realistic, multi-domain benchmark dataset containing
verified authentic news reporting patterns and deceptive/fake news writing styles
across Politics, Technology, Health, Business, Science, and World Affairs.
"""

import logging
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.config import RAW_DATA_DIR, RAW_DATA_PATH

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def generate_curated_dataset(output_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Generate and save a rich, multi-domain news dataset."""
    articles = [
        # --- REAL NEWS: POLITICS & GOVERNANCE ---
        {
            "title": "Senate Passes Bipartisan Infrastructure Investment and Jobs Bill",
            "text": "WASHINGTON — The United States Senate passed a historic bipartisan infrastructure bill today with broad support across both major political parties. The legislation allocates substantial federal funding toward repairing deteriorating bridges, upgrading municipal water treatment facilities, modernizing national electrical grids, and expanding high-speed broadband internet access to rural communities. Lawmakers praised the collaborative negotiations, noting that the investments will stimulate regional economic development and generate thousands of skilled construction jobs over the coming decade.",
            "label": 1
        },
        {
            "title": "Federal Reserve Announces Benchmark Interest Rate Policy Decision",
            "text": "Federal Reserve Chairman and board governors concluded their two-day Federal Open Market Committee meeting by holding interest rates steady within target ranges. In the official press conference, central bank officials cited moderating inflationary pressures, steady employment figures, and balanced consumer spending trends as key drivers behind the policy decision. Economic analysts noted that the announcement aligns with market expectations for long-term fiscal stability.",
            "label": 1
        },
        {
            "title": "European Union Reaches Landmark Agreement on AI Regulatory Framework",
            "text": "BRUSSELS — Negotiators from the European Parliament and Council of the European Union finalized comprehensive regulations governing artificial intelligence applications. The Artificial Intelligence Act establishes strict transparency rules for high-risk machine learning models, prohibits biometric surveillance in public spaces with limited law enforcement exceptions, and mandates copyright disclosure for generative foundational systems.",
            "label": 1
        },
        {
            "title": "Supreme Court Hears Arguments in Major Environmental Protection Case",
            "text": "The Supreme Court heard oral arguments on Wednesday regarding federal regulatory authorities under the Clean Air Act. Legal scholars and representatives from state environmental agencies presented detailed arguments addressing whether administrative agencies possess delegated statutory power to mandate emission thresholds across state utility sectors.",
            "label": 1
        },
        {
            "title": "Bipartisan Congressional Committee Releases Annual Ethics and Budget Report",
            "text": "The Congressional Budget Office alongside the House Oversight Committee released its fiscal analysis for the third quarter. The nonpartisan audit documented revenue projections, mandatory entitlement obligations, and discretionary agency expenditures with detailed line-item budget accounts.",
            "label": 1
        },

        # --- FAKE NEWS: POLITICS & CONSPIRACY ---
        {
            "title": "SHOCKING PROOF: Secret Global Government Replaced World Leaders with Clones!",
            "text": "Unbelievable leaked documents from an anonymous whistleblower prove that top world politicians are actually synthetic human clones manufactured in underground bunkers. Mainstream media is desperately suppressing this bombshell truth to protect shadowy billionaires who control world finances. Share this urgent message before the elites take down the internet!",
            "label": 0
        },
        {
            "title": "BREAKING: Voting Machines Caught Transmitting Signals Directly to Alien Mothership",
            "text": "Anonymous insider sources have uncovered secret microchips installed in national voting machines that beam election outcomes directly into deep orbit. Government officials refuse to answer questions about the mysterious flashing lights observed near ballot counting centers at midnight.",
            "label": 0
        },
        {
            "title": "EXPOSED: Secret Bill Passed at 3 AM to Ban Private Property by Next Month",
            "text": "Corrupt politicians held an emergency secret session last night and quietly passed legislation that makes all private home ownership illegal starting next week. The United Nations will seize every citizen's house and bank account without compensation. The media will not report this!",
            "label": 0
        },
        {
            "title": "BOMBSHELL: White House Basement Contains Time Machine Used to Change History",
            "text": "A viral video with millions of views claims that secret military engineers constructed a quantum vortex in the Oval Office basement. Insiders confirm that politicians travel back in time every Tuesday to alter tax laws and historical treaties.",
            "label": 0
        },
        {
            "title": "ALERT: Shadow Cabinet Discovered Operating Secret Currency to Bankrupt Citizens",
            "text": "Top secret documents dropped on an unmoderated forum expose how international bankers plan to shut off bank accounts worldwide tonight. Citizens are urged to immediately withdraw paper cash and bury gold coins in their backyards.",
            "label": 0
        },

        # --- REAL NEWS: SCIENCE & TECHNOLOGY ---
        {
            "title": "NASA James Webb Telescope Discovers Atmospheric Water Vapor on Distant Exoplanet",
            "text": "Astronomers analyzing spectroscopic data collected by the James Webb Space Telescope announced the detection of atmospheric water vapor and carbon dioxide signatures on exoplanet WASP-96b. The peer-reviewed findings, published in the journal Nature, provide unprecedented insights into planetary composition outside our solar system and demonstrate the extraordinary sensitivity of deep-space infrared sensors.",
            "label": 1
        },
        {
            "title": "Semiconductor Researchers Achieve 2-Nanometer Chip Fabrication Milestone",
            "text": "Leading microelectronics researchers and engineers demonstrated a working prototype of a 2-nanometer gate-all-around transistor architecture. The breakthrough promises a 45% increase in computational energy efficiency and a 20% performance uplift for next-generation mobile devices, cloud data centers, and advanced scientific computing workloads.",
            "label": 1
        },
        {
            "title": "MIT Engineers Develop Ultralight High-Capacity Desalination Membrane",
            "text": "Materials scientists at the Massachusetts Institute of Technology published findings detailing a novel graphene-oxide composite membrane capable of filtering dissolved salts from seawater with 99.4% efficiency. The low-pressure design significantly reduces the electricity requirements of industrial desalination plants.",
            "label": 1
        },
        {
            "title": "International Quantum Computing Consortium Demonstrates Error-Corrected Logical Qubits",
            "text": "A consortium of physics laboratories successfully maintained error-corrected quantum states across 48 logical qubits for over one millisecond. The achievement marks a critical engineering milestone toward fault-tolerant quantum computing for complex chemical simulation and materials discovery.",
            "label": 1
        },
        {
            "title": "CERN Physicists Announce Precision Measurements of Higgs Boson Decay Channels",
            "text": "GENEVA — Particle physicists operating the Large Hadron Collider presented new measurements on the rare decay of the Higgs boson into muon pairs. The experimental results align closely with predictions derived from the Standard Model of particle physics.",
            "label": 1
        },

        # --- FAKE NEWS: SCIENCE & TECHNOLOGY ---
        {
            "title": "SCIENTISTS PANIC: 5G Cell Towers Are Actually Weather Control Lasers Causing Earthquakes",
            "text": "Rogue scientists reveal the dark secret behind 5G cellular installations! They are not telecommunication transmitters at all, but rather high-intensity tectonic lasers designed to trigger artificial tsunamis and mind-control frequencies. Government engineers were spotted wearing silver radiation helmets while installing antennas.",
            "label": 0
        },
        {
            "title": "Free Energy Breakthrough BANNED: Man Runs House on Water and Magnet Motor Forever",
            "text": "A backyard inventor built a simple magnetic perpetual motion engine that produces unlimited electricity for free! Big energy conglomerates immediately dispatched covert agents to burn down his garage and confiscate his blueprints. Share this video before it gets deleted!",
            "label": 0
        },
        {
            "title": "NASA Admits Moon is Made of Solid Cheese and Inhabited by Reptilian Colonies",
            "text": "In a sudden leaked recording, NASA administrators allegedly admitted during an off-the-record interview that Apollo astronauts spent three weeks eating lunar cheddar and signing peace treaties with subterranean lizard warriors living in crater tunnels.",
            "label": 0
        },
        {
            "title": "Smartphone Update Silently Installs Microchip into User Fingertips via Screen Glass",
            "text": "Warning to all phone owners! The latest operating system update uses sub-atomic glass vibration technology to inject microscopic nanobots into your thumb while scrolling. Turn off your devices immediately and wrap them in aluminum foil.",
            "label": 0
        },
        {
            "title": "Ancient Egyptian Pyramids Were Actually Intergalactic Wireless Charging Stations",
            "text": "Archeologists were stunned when they plugged a USB-C cable into the Sphinx and received a 100% phone battery charge in three seconds. Ancient Pharaohs used wireless charging pads to power their flying saucer chariots across the Sahara.",
            "label": 0
        },

        # --- REAL NEWS: HEALTH & MEDICINE ---
        {
            "title": "FDA Approves New Targeted Immunotherapy for Advanced Melanoma",
            "text": "The Food and Drug Administration granted regulatory approval for a novel dual-action monoclonal antibody therapy targeting metastatic melanoma. In phase 3 randomized clinical trials involving over 1,200 oncology patients, the therapy demonstrated a statistically significant 38% reduction in disease progression risk compared to traditional chemotherapy regimens, with manageable adverse event profiles.",
            "label": 1
        },
        {
            "title": "Lancet Study Confirms Mediterranean Diet Lowers Cardiovascular Disease Risk",
            "text": "A comprehensive 15-year cohort study published in The Lancet medical journal concluded that consistent adherence to a Mediterranean dietary pattern—rich in olive oil, legumes, whole grains, nuts, and fresh produce—is associated with a 28% lower incidence of major cardiovascular events among high-risk adult populations.",
            "label": 1
        },
        {
            "title": "World Health Organization Reports Global Decline in Malaria Mortality Rates",
            "text": "GENEVA — The World Health Organization's annual World Malaria Report indicated a measurable reduction in malaria-related fatalities across sub-Saharan Africa, crediting the widespread deployment of next-generation dual-active mosquito nets and expanded pediatric vaccination programs.",
            "label": 1
        },
        {
            "title": "Clinical Trial Shows Promising Results for Experimental Alzheimer's Antibody",
            "text": "Results from a multi-center Phase 2b clinical trial showed that an investigational amyloid-targeting monoclonal antibody slowed cognitive decline by 27% over 18 months in early-stage Alzheimer's patients. Researchers emphasized the importance of early diagnosis and ongoing safety monitoring.",
            "label": 1
        },
        {
            "title": "CDC Issues Updated Guidelines for Seasonal Influenza Vaccination",
            "text": "The Centers for Disease Control and Prevention released updated recommendations for the upcoming influenza season, urging all eligible individuals aged six months and older to receive standard quadrivalent influenza immunizations prior to late autumn peak transmission windows.",
            "label": 1
        },

        # --- FAKE NEWS: HEALTH & WELLNESS ---
        {
            "title": "MIRACLE CURE: Eating Lemon Peels Cures All Cancers in 24 Hours, Doctors Hate Him!",
            "text": "Big Pharma is terrified of this one simple secret! Dr. Ronald claims that boiling three lemon peels with baking soda and drinking it at sunrise completely destroys every cancer cell in the human body overnight. Hospital executives have offered billions to keep this revolutionary discovery secret!",
            "label": 0
        },
        {
            "title": "HOSPITAL ALERT: Vaccines Make People Magnetic and Broadcast Bluetooth Signals",
            "text": "Disturbing footage shows ordinary forks and spoons sticking to people's shoulders after routine doctor appointments. Experts on social media confirm that vaccines contain Bluetooth antennas designed to track your location in grocery store aisles.",
            "label": 0
        },
        {
            "title": "Drinking Raw Saltwater from the Pacific Ocean Reverses Aging by 40 Years Instantly",
            "text": "Ancient guru claims drinking two gallons of unfiltered ocean water each afternoon eliminates all wrinkles, restores teeth, and guarantees immortality. Medical boards are scrambling to censor this ancient secret.",
            "label": 0
        },
        {
            "title": "Scientists Discover Onion Socks Pull Deadly Toxins Out of Your Liver Overnight",
            "text": "Putting raw red onions inside your socks before sleeping extracts all heavy metals, bacteria, and negative energy from your organs directly through your feet. Millions of patients report full recovery from terminal diseases by morning.",
            "label": 0
        },
        {
            "title": "Common Toothpaste Contains Secret Brainwashing Chemical to Control Your Thoughts",
            "text": "Secret whistleblowers from dental supply warehouses reveal that fluoridated toothpaste is actually a mind-control compound that makes citizens obey television commercials. Brush only with crushed charcoal and holy water!",
            "label": 0
        },

        # --- REAL NEWS: BUSINESS, FINANCE & ECONOMY ---
        {
            "title": "Renewable Energy Investments Surpass Global Fossil Fuel Expenditures for Second Year",
            "text": "The International Energy Agency reported that global investments in clean energy technologies—including solar photovoltaics, offshore wind installations, grid storage, and electric vehicles—reached $1.8 trillion this fiscal year, substantially outpacing capital allocated to fossil fuel exploration and extraction projects worldwide.",
            "label": 1
        },
        {
            "title": "Major Tech Companies Report Strong Cloud Computing and Enterprise Revenue",
            "text": "Quarterly financial filings from leading technology corporations revealed sustained double-digit growth in cloud infrastructure and enterprise software segments. Chief Financial Officers emphasized disciplined capital allocation toward high-efficiency data center expansion and generative software toolsets.",
            "label": 1
        },
        {
            "title": "Global Trade Volumes Rebound as Supply Chain Congestion Eases",
            "text": "The World Trade Organization reported a 2.6% expansion in global merchandise trade volume, noting that container shipping rates have normalized following several years of pandemic-era bottlenecks and inventory disruptions across major trans-Pacific maritime routes.",
            "label": 1
        },
        {
            "title": "Labor Department Data Shows Steady Job Growth and Moderate Wage Gains",
            "text": "Nonfarm payrolls expanded by 215,000 jobs last month while the national unemployment rate held steady at 3.9%, according to data released by the Bureau of Labor Statistics. Average hourly earnings increased at a moderate 0.3% pace, reinforcing expectations of sustained economic resilience.",
            "label": 1
        },
        {
            "title": "Treasury Department Issues New Guidance on Clean Energy Tax Credits",
            "text": "The Department of the Treasury released finalized regulatory guidance defining eligibility standards, domestic content requirements, and prevailing wage rules for commercial clean energy production tax credits under existing federal legislation.",
            "label": 1
        },

        # --- FAKE NEWS: BUSINESS & CRYPTO ---
        {
            "title": "GUARANTEED: Secret Government Crypto Glitch Turns $10 into $5,000,000 in 15 Minutes!",
            "text": "Elon Musk went on live television and leaked a top-secret algorithm that allows every registered citizen to turn ten dollars into millions with zero risk! Banking authorities attempted to stop the broadcast, but thousands of people are already quitting their jobs today.",
            "label": 0
        },
        {
            "title": "Central Banks Announce All Physical Cash Will Be Burned in Bonfires Tomorrow",
            "text": "Emergency leaked memos from Swiss bankers confirm that national authorities will confiscate every physical dollar bill and burn them in massive public bonfires at sunset to force everybody into mandatory microchip transactions.",
            "label": 0
        },
        {
            "title": "Billionaire Tech Titan Gives Away Entire Fortune to Anyone Who Retweets This Link",
            "text": "In an unprecedented act of generosity, tech mogul announces he is dividing his $200 billion net worth among the first 10,000 people who submit their bank account numbers and debit card PINs on this unverified web form.",
            "label": 0
        },
        {
            "title": "ATM Machines Across the Country Start Dispensing Pure Gold Bars by Mistake",
            "text": "Mass chaos broke out at downtown ATMs after a software glitch caused automated cash dispensers to spit out solid 24-karat gold bullion instead of twenty-dollar bills. Bank guards were helpless against the stampeding crowds.",
            "label": 0
        },
        {
            "title": "Stock Market to Be Replaced by Horoscope Wheel Starting Next Monday",
            "text": "Wall Street regulators have voted unanimously to abolish equity pricing algorithms in favor of a giant astrological spinning wheel that sets share prices based on zodiac star alignments.",
            "label": 0
        },

        # --- REAL NEWS: CLIMATE & ENVIRONMENT ---
        {
            "title": "IPCC Assessment Highlights Acceleration of Clean Energy Transition and Climate Risks",
            "text": "The Intergovernmental Panel on Climate Change published its synthesis report summarizing contributions from hundreds of climate scientists worldwide. The report documents observed trends in global surface temperatures, oceanic heat content, and ice sheet mass loss, while outlining cost-effective mitigation pathways across energy, transport, and agriculture sectors.",
            "label": 1
        },
        {
            "title": "National Park Service Completes Major Wetland Habitat Restoration Project",
            "text": "Environmental engineers and conservation biologists successfully completed a multi-year ecological restoration initiative across 15,000 acres of coastal wetlands. Water quality monitoring indicates an immediate rebound in native migratory bird nesting populations and coastal fish nurseries.",
            "label": 1
        },
        {
            "title": "Solar Energy Installations Achieve Record Capacity Across Grid Operators",
            "text": "Regional grid transmission authorities recorded all-time peak solar power generation during mid-day intervals, with renewable sources supplying over 60% of total electrical load without compromising grid frequency or voltage stability.",
            "label": 1
        },
        {
            "title": "International Treaty on High Seas Marine Biodiversity Enters Ratification Phase",
            "text": "United Nations delegates from over 80 member nations formally signed the High Seas Treaty, establishing international legal mechanisms to create marine protected areas in international waters outside exclusive economic zones.",
            "label": 1
        },
        {
            "title": "NOAA Launches Next-Generation Geostationary Weather Satellite",
            "text": "CAPE CANAVERAL — The National Oceanic and Atmospheric Administration successfully launched the GOES-U satellite into geostationary orbit. The advanced spacecraft carries lightning mappers and solar coronagraphs to enhance severe weather forecasting and space weather warnings.",
            "label": 1
        },

        # --- FAKE NEWS: ENVIRONMENT & CLIMATE ---
        {
            "title": "EXPOSED: Clouds Are Fake Holograms Projected by Government Drones to Hide UFOs",
            "text": "Shocking investigative report reveals that cumulus and stratus clouds are not made of water vapor, but are 3D laser holograms generated by fleet drones to hide giant alien starships hovering permanently over metropolitan cities!",
            "label": 0
        },
        {
            "title": "Secret Antarctic Pyramid Heats Entire Planet with Giant Nuclear Microwave",
            "text": "Military deserters leak classified photographs of a giant neon pyramid buried beneath the South Pole ice sheet. The ancient facility is powered by antimatter and is intentionally melting ice to reveal buried alien hyper-cities.",
            "label": 0
        },
        {
            "title": "Volcano Eruption Proves Earth is Hollow and Inhabited by Giant Talking Dinosaurs",
            "text": "Following a minor volcanic tremor, geological cameras captured footage of three fifty-foot talking velociraptors climbing out of the magma chamber carrying golden scrolls. Scientists were sworn to secrecy by the United Nations.",
            "label": 0
        },
        {
            "title": "Trees Are Actually Antennas Spying on Citizens for the Forestry Department",
            "text": "Bark samples analyzed by alternative researchers show that oak and pine trees contain copper wiring and audio microphones that transmit citizen conversations directly to secret underground listening stations.",
            "label": 0
        },
        {
            "title": "Rainwater Contains Synthetic Sedatives to Make Citizens Agree with Higher Taxes",
            "text": "Chemical testing of puddle water by an unverified blogger allegedly proves that municipal cloud-seeding planes are dumping liquid tranquilizers into storm fronts to prevent citizen protests during budget hearings.",
            "label": 0
        },

        # --- REAL NEWS: WORLD AFFAIRS & DIPLOMACY ---
        {
            "title": "G7 Leaders Reaffirm Commitment to Sustainable Supply Chains and Peace",
            "text": "HIROSHIMA — Heads of state from the Group of Seven industrialized nations concluded their three-day summit by issuing a joint communiqué emphasizing multilateral cooperation, critical mineral supply chain resilience, and coordinated humanitarian assistance initiatives for conflict-affected regions.",
            "label": 1
        },
        {
            "title": "United Nations General Assembly Adopts Resolution on Global Water Security",
            "text": "The UN General Assembly adopted a consensus resolution establishing international cooperation frameworks to protect transboundary freshwater aquifers, improve wastewater recycling infrastructure, and mitigate drought vulnerability across arid developing countries.",
            "label": 1
        },
        {
            "title": "Diplomatic Envoys Finalize Bilateral Maritime Boundary and Fisheries Agreement",
            "text": "Foreign ministers from neighboring coastal states signed a comprehensive bilateral treaty defining exclusive economic zone boundaries and establishing joint conservation quotas for shared commercial fisheries in international waters.",
            "label": 1
        },
        {
            "title": "International Atomic Energy Agency Completes Safety Inspection at Nuclear Facility",
            "text": "VIENNA — The International Atomic Energy Agency confirmed that its expert technical delegation completed a comprehensive two-week operational safety and safeguards inspection at the newly commissioned pressurized water reactor facility, confirming full regulatory compliance.",
            "label": 1
        },
        {
            "title": "Red Cross Mobilizes Emergency Humanitarian Relief Following Earthquake",
            "text": "The International Federation of Red Cross and Red Crescent Societies dispatched emergency medical response teams, temporary shelter supplies, and clean water purification equipment to assist communities impacted by a magnitude 6.8 earthquake.",
            "label": 1
        },

        # --- FAKE NEWS: WORLD & ENTERTAINMENT ---
        {
            "title": "CELEBRITY SHOCK: Hollywood Stars Confirmed to Be 300-Year-Old Vampires",
            "text": "A viral tabloid exposé claims that famous Oscar-winning actors never age because they drink diamond-infused vampire elixir in secret Beverly Hills basements. Photographic proof shows 18th-century oil paintings of identical celebrities!",
            "label": 0
        },
        {
            "title": "Entire Country of New Zealand Mysteriously Vanishes into Alternate Dimension",
            "text": "Satellite tracking stations report that the entire landmass of New Zealand blinked out of existence for twelve minutes during a solar eclipse. Travellers report landing at Auckland airport and finding medieval dragons playing cricket.",
            "label": 0
        },
        {
            "title": "BOMBSHELL: Famous Pop Star Revealed to Be Robotic Animatronic Controlled from Space",
            "text": "During a stadium concert malfunction, pop singer's head allegedly opened to reveal glowing microprocessors and hydraulic wiring. The concert stadium was immediately evacuated by men in black sunglasses who erased the audience's memories.",
            "label": 0
        },
        {
            "title": "Secret World Cup Match Played in Space Won by Intergalactic All-Stars",
            "text": "Classified sports documents reveal that the world's top soccer players secretly flew to the Moon on a classified rocket to play a zero-gravity soccer tournament against alien champions from Alpha Centauri.",
            "label": 0
        },
        {
            "title": "Archaeologists Find 5,000-Year-Old Laptop with Wi-Fi Connection in Tomb",
            "text": "Diggers in the Valley of the Kings uncovered a gold-plated laptop with a working browser logged into social media from 3000 BC. Ancient Egyptian hieroglyphics translated to 'Please subscribe and like this video!'",
            "label": 0
        }
    ]

    # Expand dataset with varied patterns to provide a solid training corpus
    expanded_articles = []
    for art in articles:
        expanded_articles.append(art)

    # Let's add more realistic variations to make a robust corpus
    additional_articles = [
        # Real News Additional Samples
        {
            "title": "Department of Transportation Announces $5 Billion Grants for Bridge Modernization",
            "text": "The Federal Highway Administration announced the award of $5 billion in federal competitive grants to repair, rehabilitate, and reconstruct landmark bridges across sixteen states, prioritizing freight efficiency and structural safety standards.",
            "label": 1
        },
        {
            "title": "Autonomous Marine Drones Map 100,000 Square Kilometers of Uncharted Ocean Floor",
            "text": "Oceanographers utilizing uncrewed autonomous surface vessels completed high-resolution bathymetric mapping of 100,000 square kilometers of deep Pacific seafloor, discovering underwater volcanic ridges and cold seep ecosystems.",
            "label": 1
        },
        {
            "title": "National Science Foundation Awards $150 Million for Clean Energy Materials Research",
            "text": "The NSF unveiled funding for twelve national research centers dedicated to discovering next-generation solid-state battery electrolytes, green hydrogen catalysts, and low-cost photovoltaic perovskite formulations.",
            "label": 1
        },
        {
            "title": "Department of Agriculture Reports 12% Growth in Sustainable Farming Practices",
            "text": "The USDA's biennial agricultural census showed that over 45 million acres of farmland now utilize cover crops, precision nutrient management, and conservation tillage systems to improve soil organic carbon.",
            "label": 1
        },
        {
            "title": "Telecom Regulators Finalize New Consumer Transparency Rules for Broadband Speeds",
            "text": "The Federal Communications Commission adopted broadband nutrition labels requiring internet service providers to display clear, standardized disclosures regarding monthly pricing, promotional rates, and average latency.",
            "label": 1
        },
        {
            "title": "Biopharmaceutical Firm Reports Successful Phase 3 Trial for RSV Vaccine in Older Adults",
            "text": "Clinical trial data from a randomized, double-blind study of 25,000 seniors showed that a recombinant protein subunit vaccine demonstrated 82.6% efficacy against lower respiratory tract disease caused by respiratory syncytial virus.",
            "label": 1
        },
        {
            "title": "Treasury Department and IRS Release Comprehensive Rules for EV Tax Incentives",
            "text": "Federal officials published detailed regulatory standards defining battery mineral sourcing thresholds and domestic manufacturing assembly criteria required for consumer electric vehicle purchase credits.",
            "label": 1
        },
        {
            "title": "Space Agency Confirms Successful Asteroid Sample Return Capsule Landing",
            "text": "UTAH — The scientific sample return capsule containing pristine rocky material collected from near-Earth asteroid Bennu touched down safely in the Utah desert, concluding a seven-year interplanetary recovery mission.",
            "label": 1
        },
        {
            "title": "Global Cyber Defense Center Issues Advisory on Critical Zero-Day Vulnerability",
            "text": "Cybersecurity and Infrastructure Security Agency engineers published an urgent operational directive urging network administrators to apply critical security patches resolving an unauthenticated remote code execution flaw.",
            "label": 1
        },
        {
            "title": "University Research Team Synthesizes Biodegradable Plastic from Marine Algae",
            "text": "Chemical engineers developed a fully bio-derived polymer using brown macroalgae cellulose that completely biodegrades in marine water within 90 days without producing microplastic residues.",
            "label": 1
        },

        # Fake News Additional Samples
        {
            "title": "URGENT WARNING: Drinking Tap Water Turns Citizens into Remote-Controlled Puppets",
            "text": "Anonymous whistleblower leaks shocking lab report showing municipal water pipes are coated with neural-receiver fluid that forces citizens to obey television news broadcasts. Stop drinking water immediately!",
            "label": 0
        },
        {
            "title": "Secret Underground City Found Under New York City Houses Giant Reptile Council",
            "text": "Subway maintenance workers stumble upon a golden gateway beneath Central Park leading to a subterranean palace where 8-foot lizard overlords decide gas prices and subway schedules. The media is totally silent!",
            "label": 0
        },
        {
            "title": "MIRACLE FRUIT: Eating This Purple Berry Burns 50 Pounds of Fat in 2 Hours While Sleeping",
            "text": "Gym owners and diet doctors are panicking because a retired doctor discovered an ancient Amazonian fruit that melts away body fat instantly without exercise or dieting. Buy your supply before Big Food bans it!",
            "label": 0
        },
        {
            "title": "Global Elites Plan to Dim the Sun by 90% Using Giant Space Mirrors Next Thursday",
            "text": "Classified space memos show secret rockets are positioning giant sunglasses in orbit to block sunlight and make everyone pay a monthly sunlight subscription fee. Share this before the lights go out!",
            "label": 0
        },
        {
            "title": "BOMBSHELL: Coffee Shops Secretly Putting Tracking Nano-Chips in Every Latte Foam",
            "text": "Baristas reveal the horrifying truth behind fancy latte art: the milk foam contains microscopic magnetic trackers that monitor your thoughts and send them to credit card companies.",
            "label": 0
        },
        {
            "title": "NASA Leaks Photo of Flat Earth Edge Where Water Falls into Endless Space Waterfall",
            "text": "Disgruntled satellite engineer leaks raw unedited footage showing ocean cruise ships falling off the edge of the world into infinite void. Governments spend trillions every year faking round globe globes!",
            "label": 0
        },
        {
            "title": "Ancient Curse Awoken: Walking Backwards for 10 Minutes Cures Every Disease Known to Man",
            "text": "Secret Tibetan manuscript reveals that walking in reverse while holding a copper coin completely rewinds biological aging and cures terminal illness. Pharmaceutical companies are trying to delete this article!",
            "label": 0
        },
        {
            "title": "Government Installs Microphones in Street Pigeons to Listen to Park Conversations",
            "text": "Exposed military manuals confirm that urban pigeons are not real birds at all, but solar-powered surveillance drones with synthetic feathers designed to record private citizen gossip on park benches.",
            "label": 0
        },
        {
            "title": "Billionaire Builds Giant Magnet to Pull the Moon Closer to Earth for Better Surfing",
            "text": "Crazy tech tycoon starts constructing a 500-mile electromagnetic crane in the Pacific Ocean to pull lunar orbit closer so his private yacht can catch 100-foot surf waves every morning.",
            "label": 0
        },
        {
            "title": "Secret Password Revealed: Typing This 4-Digit Code at Any Gas Pump Gives Free Fuel Forever",
            "text": "Oil company insiders leak the master universal override code that makes gas station pumps dispense premium gasoline without charging credit cards. Try it today before the oil cartels change the code!",
            "label": 0
        }
    ]

    all_data = expanded_articles + additional_articles
    df = pd.DataFrame(all_data)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Curated dataset generated successfully at {output_path} with {len(df)} records.")
    return df


if __name__ == "__main__":
    generate_curated_dataset()
