Column finding loop:

- Inputs: blocks, edges, symbol table, reverse index, file and folder tree, entry pts, existing doc file summaries (initial context):  
  - Folder tree: start with top level folders, expand largest folders one at a time while token budget allows  
    - E.g. how it looks: src-\>auth, services, \-\>4 files, 44 files, block\_count\_num, \[terms from glossary\]  
  - Entry pts: grouped by kind (http, cli, etc), then store by route prefix or folder  
  - Docs: doc headline/outline. Short readmes  
  - Also store glossary and basic repo stats  
- Prompt assembly: (static parts come first for prompt caching)  
  - Base: (vocab, rules); role: what a good component looks like, exploration guidance, decision guidance, stop conditions, summaries, status header (appended by harness before every call)  
  - Tools: expand folder (written later), file outline, getblock, neighbors, grep, list entry pts, read\_doc, expand\_issue, set\_hypothesis, add\_question, note (to some md file)  
- Phase A: survey  
  - LLM expands part of summary:  
    - Uncertain (can I write rule with confidence)  
    - At stake (does it cover enough blocks)  
    - Decision changing: could I find change about which component exists  
    - Invisible to checker  
  - Patterns: (written later)  
  - Order of works:  
    - Write hypothesis for top level folder  
    - Record open questions with estimated block counts  
    - Answer highest ranked questions (sort by block counts and just give in that order, llm can decide, batched answering is best i believe): expand folder, file outline, getblock  
- Component model:  
  - Doc: components, expected mappings, rules  
  - Applying rules: dir (blocks in files under folder glob), file (blocks in file matching a glob), sym (blocks whose qualified name matches), block (one block id)  
  - For every block: collect matching rules (path trie for dir/file, name index for sym, id lookup for block)  
  - Keep most specific block\>sym\>file\>dir (among dir deepest folders win)  
  - Tie in specificity between different components (conflict), no match-\>unmapped  
- Checker code:  
  - Edge weights given  
  - Component graph, W\[A-\>B\]+=w (whose labels differ), N\[A-\>B\]+=1  
  - Problem detection:  
    - Unmapped (block has no rule)-\> 1 (confidence)  
    - Conflict (tie between rules) \-\> 1  
    - Divergence (not in expected, B not equal shared, N\>=3)-\>clamp(log2(W/(out(A)\*out(B)/total)))/3  
    - Low cohesion (check size\>=5), clamp((median-coh(c))/median), coh=internal/(internal+out+in)  
    - Absence (small fixed value)-\>1   
    - Split candidate C (\>=2 internal groups each \>=5 blocks and 20% of C), (1-cross)/(expected cross)  
    - Misplaced block (blocks in group) in b in C (clamp(log2(dep(b,d)/dep(b,c)))/2), best other D has \>=3 edges to b  
    - Dead rule-\>1  
    - Abstraction state  
  - Ranking  
    - Problems sharing many evidence blocks merge into one issue  
    - Score (sev(issue))=sum of impact\*confidence over problems  
    - Filter out and ‘already accepted’  
    - Sort and show LLM, only show evidence for topmost ones, let LLM decide what to ivnestigate  
  - (Issues, questions, actions)-\>list in harness, after fixing issues run check  
  - Harness (status header): budget, phase A, e.g. (coverage x/n folders (missing y), open Q, (\~520 blocks), Q2)  
  - Phase b: 7 open issues, top severity 18, abstraction: shared 22% of x  
  - Subagents in large repos:  
    - explore\_area(question, budget) Phase A  
    - investigate\_issue(issue, budget) Phase B

Row Finding Protocol:

- Trigger from indexing (code checks groupings, every trigger is in one row, in one row do triggers share any functions, are there distinct 2 rows with a massive union, (shouldn’t happen: route between different rows), row’s trace, (shouldn’t happen: runs into another row’s handler), these are checks where this shouldn’t happen: capability row with only cron, CLI triggers, or independent rows with routes to other rows)  
- Feed LLM compressed view of triggers  
  - Rank (give sorted) by score=size\*uncertainty\*(1+2\*changed share), changed share is how much of trace is changed code, uncertainty computed in indexing, size is number of funcs  
  - LLM gets tools:  
    - expand(group), get\_trace(T), compare(T1, T2) (set difference), get\_block, assign(T,row), create\_row, merge\_row  
  - Shared functions (for this process llm can also use previous tools):   
    - Foundation and cross cutting rows  
      - score=spread\*payoff\*(1+2\*changed share), spread=how many rows contain it, payoff=how much the traces would shrink if it were marked  
      - Batch calls, also tell LLM to group triggers into rows (capability (outside system)), system itself (independent) 

The agentic harness for row finding protocol should share all the foundational stuff as column finding protocol (so if i have not included some stuff that is in column then it prolly is also in row, as long as row algorithm doesnt change, what i mean by this is like summarization, status header, etc)