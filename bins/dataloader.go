package bins

import (
	"bufio"
	"bytes"
	"encoding/json"
	"log"
	"os"
	"strconv"
	"strings"

	"github.com/sirupsen/logrus"
	"pillar/globals"
)

func Must(err error) {
	if err != nil {
		log.Fatal(err)
	}
}

type beirDoc struct {
	ID       string          `json:"_id"`
	Title    string          `json:"title"`
	Text     string          `json:"text"`
	Abstract string          `json:"abstract"` // used by SciFact
	Metadata json.RawMessage `json:"metadata"`
}

type qrels map[string]map[string]int

func LoadCorpus(path string) ([]beirDoc, error) {
	f, err := os.Open(path)
	Must(err)
	defer f.Close()

	var ds []beirDoc
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1024), 10*1024*1024)
	for sc.Scan() {
		raw := sc.Bytes()
		dec := json.NewDecoder(bytes.NewReader(raw))
		dec.DisallowUnknownFields()

		var d beirDoc
		if err := dec.Decode(&d); err != nil {
			if strings.HasPrefix(err.Error(), "json: unknown field") {
				logrus.Errorf("unknown JSON field in line: %v", err)
				logrus.Errorf("Raw JSON line: %s", raw)
			}
		}

		body := d.Text
		if body == "" {
			body = d.Abstract
		}
		ds = append(ds, beirDoc{ID: d.ID, Title: d.Title, Text: body})
	}
	return ds, sc.Err()
}

// LoadCorpusIDs returns only the "_id" of every document in file order.
func LoadCorpusIDs(path string) ([]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	type idOnly struct {
		ID string `json:"_id"`
	}

	ids := make([]string, 0, 1<<16)
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1024), 10*1024*1024)
	for sc.Scan() {
		var d idOnly
		if err := json.Unmarshal(sc.Bytes(), &d); err != nil {
			logrus.Errorf("Corpus JSON parse error: %v", err)
		}
		ids = append(ids, d.ID)
	}
	return ids, sc.Err()
}

func LoadQueries(queryPath string) ([]globals.Query, error) {
	f, err := os.Open(queryPath)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var qs []globals.Query
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1024), 1024*1024)
	for sc.Scan() {
		var q globals.Query
		if err := json.Unmarshal(sc.Bytes(), &q); err == nil {
			if q.ID == "" {
				if q.AltID != "" {
					q.ID = q.AltID
				} else if q.QueryID != "" {
					q.ID = q.QueryID
				}
			}
			if q.ID == "" {
				logrus.Warnf("Skipping query with empty ID: %s", string(sc.Bytes()))
				continue
			}
			qs = append(qs, q)
		} else {
			logrus.Errorf("Query JSON parse error: %v", err)
		}
	}
	return qs, sc.Err()
}

func LoadQrels(path string) (qrels, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	rel := make(qrels)
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.Fields(sc.Text())
		if len(line) < 3 {
			continue
		}
		var qid, docid, score string
		if len(line) > 3 {
			qid, docid, score = line[0], line[2], line[3]
		} else {
			qid, docid, score = line[0], line[1], line[2]
		}
		v, _ := strconv.Atoi(score)
		if v <= 0 {
			continue
		}
		if _, ok := rel[qid]; !ok {
			rel[qid] = make(map[string]int)
		}
		rel[qid][docid] = v
	}
	return rel, sc.Err()
}
