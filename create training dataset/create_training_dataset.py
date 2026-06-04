import os
import re
import sys
import time
import concurrent.futures
from collections import defaultdict
import httpx
from pymongo import MongoClient, InsertOne
from dotenv import load_dotenv
from lxml import etree
from tenacity import retry, stop_after_attempt, wait_exponential

MESH_ID_PATTERN = re.compile(r"^[DQC]\d+$")

# Limit the number of processed records (set to None for all 400k+ records)
LIMIT = None 

def get_mesh_id(uri):
    if not uri:
        return ""
    return uri.split("/")[-1]

@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True
)
def fetch_xml_batch(pmids, api_key, email, tool_name):
    params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "rettype": "xml",
        "tool": tool_name,
        "email": email
    }
    if api_key:
        params["api_key"] = api_key
        
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    resp = httpx.post(url, data=params, timeout=30)
    resp.raise_for_status()
    return resp.content

def process_batch(batch_pmids, api_key, email, tool_name, db_pubmed, articles_col_name, mesh_dict_lookup):
    # 1. Fetch metadata from local LATEST_PUBMED collection
    batch_articles = list(db_pubmed[articles_col_name].find({"pmid": {"$in": batch_pmids}}))
    article_map = {a["pmid"]: a for a in batch_articles}

    # 2. Fetch ground-truth Major/Minor XML attributes from NCBI E-utilities
    try:
        xml_bytes = fetch_xml_batch(batch_pmids, api_key, email, tool_name)
        root = etree.fromstring(xml_bytes)
        xml_mesh_data = {}
        for pubmed_article in root.xpath("//PubmedArticle"):
            pmid_nodes = pubmed_article.xpath(".//PMID/text()")
            if not pmid_nodes:
                continue
            pmid = pmid_nodes[0].strip()
            
            mesh_list = []
            for mh in pubmed_article.xpath(".//MeshHeading"):
                desc = mh.xpath("DescriptorName")
                if desc:
                    mesh_id = desc[0].get("UI") or ""
                    mesh_name = desc[0].text or ""
                    is_major = desc[0].get("MajorTopicYN") == "Y"
                    
                    if mesh_id and mesh_name:
                        mesh_list.append({
                            "mesh_id": mesh_id,
                            "mesh_name": mesh_name,
                            "is_major_topic": is_major
                        })
            xml_mesh_data[pmid] = mesh_list
    except Exception as e:
        # Print error but keep going for robust execution
        print(f"Error fetching/parsing XML for batch of size {len(batch_pmids)}: {e}")
        xml_mesh_data = {}
        
    docs_to_insert = []
    skipped_no_mesh = 0
    skipped_obsolete = 0

    # 3. Format and validate documents
    for pmid in batch_pmids:
        art = article_map.get(pmid)
        if not art:
            continue
            
        terms = xml_mesh_data.get(pmid)
        if not terms:
            skipped_no_mesh += 1
            continue
            
        validated_terms = []
        validated_ids = []
        validated_names = []
        
        for t in terms:
            mid = t["mesh_id"]
            
            # Check format
            if not MESH_ID_PATTERN.match(mid):
                continue
                
            # Validate against dictionary
            dict_info = mesh_dict_lookup.get(mid)
            if not dict_info or dict_info["is_obsolete"]:
                continue
                
            validated_terms.append({
                "mesh_id": mid,
                "mesh_name": dict_info["mesh_name"] or t["mesh_name"],
                "is_major_topic": t["is_major_topic"]
            })
            validated_ids.append(mid)
            validated_names.append(dict_info["mesh_name"] or t["mesh_name"])
            
        if not validated_terms:
            skipped_obsolete += 1
            continue
            
        title = art.get("title") or ""
        abstract = art.get("abstract") or ""
        text_field = f"{title}\n[SEP]\n{abstract}"
        keywords = art.get("keywords") or art.get("keywords_json") or []
        
        pub_type_raw = art.get("pub_type") or ""
        pub_type = [pt.strip() for pt in pub_type_raw.split(";") if pt.strip()]

        pub_year_raw = art.get("pub_year")
        pub_year = None
        if pub_year_raw:
            try:
                pub_year = int(str(pub_year_raw).strip()[:4])
            except ValueError:
                pass

        doc = {
            "pmid": pmid,
            "title": title,
            "abstract": abstract,
            "text": text_field,
            "keywords": keywords,
            "journal": art.get("journal") or "",
            "pub_type": pub_type,
            "pub_year": pub_year,
            "doi": art.get("doi") or "",
            "mesh_terms": validated_terms,
            "mesh_ids": validated_ids,
            "mesh_names": validated_names
        }
        docs_to_insert.append(InsertOne(doc))

    return docs_to_insert, skipped_no_mesh, skipped_obsolete

def main():
    # Load env variables from the workspace folder
    workspace_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    load_dotenv(os.path.join(workspace_dir, ".env"))

    mongo_uri = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
    mesh_db_name = os.getenv("MESH_DB_NAME", "test")
    
    # Updated: Using the new PUBMED_NEW_ALL database and LATEST_PUBMED collection
    pubmed_db_name = "PUBMED_NEW_ALL"
    articles_col_name = "LATEST_PUBMED"
    
    ncbi_api_key = os.getenv("NCBI_API_KEY", "").strip()
    ncbi_email = os.getenv("NCBI_EMAIL", "user@example.com")
    tool_name = os.getenv("TOOL_NAME", "pubmed_ingestion_tool")

    print(f"Connecting to MongoDB at {mongo_uri}")
    client = MongoClient(mongo_uri)
    
    db_source = client[mesh_db_name]
    db_pubmed = client[pubmed_db_name]
    
    # Target Database
    db_target = client["model_training_dataset"]
    
    print("\n=== STEP 1: Creating MeSH Dictionary Collection ===")
    
    # Build tree numbers map from flatten_mesh.mesh_data if it exists
    print("Loading tree numbers from flatten_mesh...")
    tree_map = {}
    db_flat = client["flatten_mesh"]
    if "mesh_data" in db_flat.list_collection_names():
        cursor = db_flat["mesh_data"].find({}, {"id": 1, "treeNumbers": 1})
        for doc in cursor:
            fid = doc.get("id")
            if fid:
                tree_map[fid] = doc.get("treeNumbers") or []
    print(f"Loaded {len(tree_map)} tree number mappings.")

    # Build parent and child mappings from test.concept_hierarchy
    print("Loading parent-child relationships from hierarchy...")
    parent_mesh_map = defaultdict(list)
    child_mesh_map = defaultdict(list)
    h_cursor = db_source["concept_hierarchy"].find(
        {"relationshipType": "subClassOf"},
        {"parentConceptId": 1, "childConceptId": 1}
    )
    for rel in h_cursor:
        p_cid = rel.get("parentConceptId")
        c_cid = rel.get("childConceptId")
        if p_cid and c_cid:
            p_id = get_mesh_id(p_cid)
            c_id = get_mesh_id(c_cid)
            parent_mesh_map[c_id].append(p_id)
            child_mesh_map[p_id].append(c_id)
    print("Hierarchy maps built.")

    # Load and build MeSH Dictionary
    print("Processing concepts and writing to mesh_dictionary...")
    db_target["mesh_dictionary"].drop()
    print("Dropped old 'mesh_dictionary' collection.")

    concepts_cursor = db_source["concepts"].find(
        {},
        {"conceptId": 1, "prefLabel": 1, "definitions": 1, "scopeStatement": 1, "synonyms": 1, "semanticTypes": 1, "obsolete": 1}
    )

    dict_bulk = []
    # We will keep a local map for fast label & obsolete validation of MeSH IDs in Step 2
    mesh_dict_lookup = {}

    for doc in concepts_cursor:
        cid = doc.get("conceptId")
        if not cid:
            continue
        
        mid = get_mesh_id(cid)
        pref_label = doc.get("prefLabel") or ""
        synonyms = doc.get("synonyms") or []
        
        # Determine definition for scopeStatement fallback
        defs = doc.get("definitions") or []
        scope = doc.get("scopeStatement") or (defs[0] if defs else "")
        
        sem_types = [st.split("/")[-1] for st in doc.get("semanticTypes", [])]
        is_obsolete = doc.get("obsolete", False)
        
        parent_ids = parent_mesh_map.get(mid, [])
        child_ids = child_mesh_map.get(mid, [])
        t_nums = tree_map.get(mid, [])

        dict_entry = {
            "mesh_id": mid,
            "prefLabel": pref_label,
            "synonyms": synonyms,
            "scopeStatement": scope,
            "semanticTypes": sem_types,
            "treeNumbers": t_nums,
            "parent_mesh_ids": parent_ids,
            "child_mesh_ids": child_ids,
            "is_obsolete": is_obsolete,
        }

        dict_bulk.append(InsertOne(dict_entry))
        mesh_dict_lookup[mid] = {
            "mesh_name": pref_label,
            "is_obsolete": is_obsolete
        }

        if len(dict_bulk) >= 20000:
            db_target["mesh_dictionary"].bulk_write(dict_bulk, ordered=False)
            dict_bulk = []

    if dict_bulk:
        db_target["mesh_dictionary"].bulk_write(dict_bulk, ordered=False)

    print(f"Created dictionary with {len(mesh_dict_lookup)} terms.")
    db_target["mesh_dictionary"].create_index("mesh_id", unique=True)
    print("Created unique index on mesh_id in mesh_dictionary.")

    print("\n=== STEP 2: Building Training Dataset from PubMed Articles ===")
    
    # Retrieve eligible PMIDs
    print("Finding eligible articles with MeSH terms and non-empty abstracts...")
    articles_cursor = db_pubmed[articles_col_name].find(
        {
            "mesh_terms_json": {"$exists": True, "$not": {"$size": 0}},
            "abstract": {"$ne": "", "$exists": True}
        },
        {"pmid": 1}
    )
    
    pmids = []
    seen_pmids = set()
    for doc in articles_cursor:
        pmid = doc.get("pmid")
        if pmid and pmid not in seen_pmids:
            seen_pmids.add(pmid)
            pmids.append(pmid)
            
    print(f"Found {len(pmids)} unique eligible articles.")
    
    if LIMIT:
        pmids = pmids[:LIMIT]
        print(f"Limited to first {LIMIT} records.")

    if not pmids:
        print("No eligible articles found. Exiting.")
        return

    # Drop existing training collection
    db_target["mesh_training_data"].drop()
    print("Dropped old 'mesh_training_data' collection.")
    
    # Create Indexes immediately to enforce uniqueness during insertion
    db_target["mesh_training_data"].create_index("pmid", unique=True)
    db_target["mesh_training_data"].create_index("mesh_ids")
    print("Created unique index on pmid and index on mesh_ids.")


    batch_size = 500
    total_records = len(pmids)
    batches = [pmids[i : i + batch_size] for i in range(0, total_records, batch_size)]
    
    inserted_count = 0
    skipped_no_mesh = 0
    skipped_obsolete = 0

    max_workers = 5
    print(f"Starting threaded execution with {max_workers} workers to fetch/process {len(batches)} batches...")
    
    # Thread pool for parallel XML fetching and processing
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_batch = {
            executor.submit(
                process_batch, 
                batch, 
                ncbi_api_key, 
                ncbi_email, 
                tool_name, 
                db_pubmed, 
                articles_col_name, 
                mesh_dict_lookup
            ): idx
            for idx, batch in enumerate(batches)
        }
        
        for future in concurrent.futures.as_completed(future_to_batch):
            batch_idx = future_to_batch[future]
            try:
                docs, skip_nm, skip_obs = future.result()
                if docs:
                    db_target["mesh_training_data"].bulk_write(docs, ordered=False)
                    inserted_count += len(docs)
                skipped_no_mesh += skip_nm
                skipped_obsolete += skip_obs
                
                print(f"Batch {batch_idx + 1}/{len(batches)} completed. Total Inserted: {inserted_count}/{total_records}")
            except Exception as exc:
                print(f"Batch {batch_idx + 1} generated an exception: {exc}")
                
            # Rate limit mitigation: sleep slightly
            time.sleep(0.05)

    print(f"\nTraining dataset population complete:")
    print(f"  - Total processed and inserted: {inserted_count}")
    print(f"  - Skipped (no XML MeSH found): {skipped_no_mesh}")
    print(f"  - Skipped (all MeSH terms obsolete/invalid): {skipped_obsolete}")
    
    print("\nSUCCESS: Database 'model_training_dataset' is fully created and populated from the new PUBMED_NEW_ALL database!")

if __name__ == "__main__":
    main()
