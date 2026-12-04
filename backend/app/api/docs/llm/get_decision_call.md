Poll a Decision job. Returns the job status and, once it has succeeded, the decision result (`choice`, `confidence`, `probabilities`) in `llm_response.response.output.content`.

Only Decision jobs are returned here; any other job id is a `404`.
