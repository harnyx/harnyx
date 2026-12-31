# Platform API reference (generated)

Generated from FastAPI OpenAPI.

## Domains
- [endpoint-assignments](#endpoint-assignments)
  - [POST /v1/endpoint-assignments/{assignment_id}/failure](#endpoint-post-v1-endpoint-assignments-assignment_id-failure)
  - [GET /v1/endpoint-assignments/{assignment_id}/input-manifest](#endpoint-get-v1-endpoint-assignments-assignment_id-input-manifest)
  - [POST /v1/endpoint-assignments/{assignment_id}/report](#endpoint-post-v1-endpoint-assignments-assignment_id-report)
  - [POST /v1/endpoint-assignments/{assignment_id}/saved](#endpoint-post-v1-endpoint-assignments-assignment_id-saved)
  - [POST /v1/endpoint-assignments/{assignment_id}/search](#endpoint-post-v1-endpoint-assignments-assignment_id-search)
  - [POST /v1/endpoint-assignments/{assignment_id}/start](#endpoint-post-v1-endpoint-assignments-assignment_id-start)
- [feeds](#feeds)
  - [POST /v1/feeds/search](#endpoint-post-v1-feeds-search)
  - [POST /v1/feeds/{feed_id}/tool/search](#endpoint-post-v1-feeds-feed_id-tool-search)
- [miner-config](#miner-config)
  - [GET /v1/miner-config](#endpoint-get-v1-miner-config)
  - [PUT /v1/miner-config](#endpoint-put-v1-miner-config)
  - [DELETE /v1/miner-config](#endpoint-delete-v1-miner-config)
- [miner-task-batches](#miner-task-batches)
  - [POST /v1/miner-task-batches/batch](#endpoint-post-v1-miner-task-batches-batch)
  - [GET /v1/miner-task-batches/batch/{batch_id}](#endpoint-get-v1-miner-task-batches-batch-batch_id)
  - [GET /v1/miner-task-batches/{batch_id}/artifacts/{artifact_id}](#endpoint-get-v1-miner-task-batches-batch_id-artifacts-artifact_id)
- [miner-task-work](#miner-task-work)
  - [POST /v2/miner-task-work/executions](#endpoint-post-v2-miner-task-work-executions)
  - [GET /v2/miner-task-work/input-manifests/{task_id}](#endpoint-get-v2-miner-task-work-input-manifests-task_id)
  - [POST /v2/miner-task-work/results](#endpoint-post-v2-miner-task-work-results)
  - [POST /v2/miner-task-work/scoreable-executions](#endpoint-post-v2-miner-task-work-scoreable-executions)
  - [POST /v2/miner-task-work/tasks](#endpoint-post-v2-miner-task-work-tasks)
- [miners](#miners)
  - [POST /v1/miners/register](#endpoint-post-v1-miners-register)
  - [POST /v1/miners/scripts](#endpoint-post-v1-miners-scripts)
- [platform-tool-proxy](#platform-tool-proxy)
  - [POST /v1/platform-tool-proxy/grants](#endpoint-post-v1-platform-tool-proxy-grants)
- [rating-comparisons](#rating-comparisons)
  - [GET /v1/rating-comparisons](#endpoint-get-v1-rating-comparisons)
  - [POST /v1/rating-comparisons/admissions](#endpoint-post-v1-rating-comparisons-admissions)
  - [POST /v1/rating-comparisons/{comparison_id}/judgment](#endpoint-post-v1-rating-comparisons-comparison_id-judgment)
- [repo-search](#repo-search)
  - [POST /v1/repo-search/ensure-index](#endpoint-post-v1-repo-search-ensure-index)
  - [POST /v1/repo-search/get-file](#endpoint-post-v1-repo-search-get-file)
  - [POST /v1/repo-search/search](#endpoint-post-v1-repo-search-search)
  - [POST /v1/repo-search/tool/get-file](#endpoint-post-v1-repo-search-tool-get-file)
  - [POST /v1/repo-search/tool/search](#endpoint-post-v1-repo-search-tool-search)
- [validators](#validators)
  - [POST /v1/validators/register](#endpoint-post-v1-validators-register)
- [weights](#weights)
  - [GET /v1/weights](#endpoint-get-v1-weights)
- [Misc](#misc)
  - [GET /healthz](#endpoint-get-healthz)
  - [GET /readyz](#endpoint-get-readyz)

## endpoint-assignments

### {assignment_id}

#### failure

<a id="endpoint-post-v1-endpoint-assignments-assignment_id-failure"></a>
##### POST /v1/endpoint-assignments/{assignment_id}/failure

Accept Failure

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Parameters**
| Param | In | Req | Notes |
| --- | --- | --- | --- |
| `assignment_id` | path | req | `string` (format: uuid) |

**Request**
Content-Type: `application/json`
Body: [EndpointFailureReport](#model-endpointfailurereport)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `attempted_at` |  |  | req | `string` (format: date-time) |
| `delegation` |  |  | req | [EndpointFailureReportEndpointDelegation](#model-endpointfailurereportendpointdelegation) |
|  | `body_utf8` |  | req | `string` |
|  | `platform_hotkey` |  | req | `string` |
|  | `signature_hex` |  | req | `string` |
| `observed_through` |  |  | req | `string` (format: date-time) |
| `outcome` |  |  | opt | `string` (default: attempted_no_valid_answer) |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [EndpointFailureAcknowledgement](#model-endpointfailureacknowledgement)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `recorded` |  |  | req | `boolean` |

`401` Missing or invalid authentication.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |

`403` Assignment operation is not authorized.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |

`404` Assignment not found.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |

`413` Request body exceeds the size limit.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |

`422` Invalid assignment path, request body, or binding.
Content-Type: `application/json`
Body: anyOf: `object` OR `object`

(no documented fields)

`503` Endpoint execution is unavailable.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |


#### input-manifest

<a id="endpoint-get-v1-endpoint-assignments-assignment_id-input-manifest"></a>
##### GET /v1/endpoint-assignments/{assignment_id}/input-manifest

Input Manifest

**Auth**: InputManifestBearer

**Parameters**
| Param | In | Req | Notes |
| --- | --- | --- | --- |
| `assignment_id` | path | req | `string` (format: uuid) |

**Responses**
`200` Files and assignment-scoped S3 GET URLs.
Content-Type: `application/json`
Body: [EndpointInputManifest](#model-endpointinputmanifest)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `files` |  |  | req | array[[CompetitionInputDownload](#model-competitioninputdownload)] |
|  | `download_url` |  | req | `string` |
|  | `filename` |  | req | `string` |
|  | `sha256` |  | req | `string` |
|  | `size_bytes` |  | req | `integer` |

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |


#### report

<a id="endpoint-post-v1-endpoint-assignments-assignment_id-report"></a>
##### POST /v1/endpoint-assignments/{assignment_id}/report

Accept Report

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Parameters**
| Param | In | Req | Notes |
| --- | --- | --- | --- |
| `assignment_id` | path | req | `string` (format: uuid) |

**Request**
Content-Type: `application/json`
Body: [EndpointResponseReport](#model-endpointresponsereport)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `callback_base64` |  |  | req | `string` |
| `delegation` |  |  | req | [EndpointResponseReportEndpointDelegation](#model-endpointresponsereportendpointdelegation) |
|  | `body_utf8` |  | req | `string` |
|  | `platform_hotkey` |  | req | `string` |
|  | `signature_hex` |  | req | `string` |
| `received_at` |  |  | req | `string` (format: date-time) |
| `signature_hex` |  |  | req | `string` |
| `signed_callback_path` |  |  | req | `string` |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [EndpointCallbackAcknowledgement](#model-endpointcallbackacknowledgement)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `durable_terminal_result` |  |  | req | [EndpointDurableTerminalResult](#model-endpointdurableterminalresult) |

`401` Missing or invalid authentication.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |

`403` Assignment operation is not authorized.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |

`404` Assignment not found.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |

`413` Request body exceeds the size limit.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |

`422` Invalid assignment path, request body, or binding.
Content-Type: `application/json`
Body: anyOf: `object` OR `object`

(no documented fields)

`503` Endpoint execution is unavailable.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |


#### saved

<a id="endpoint-post-v1-endpoint-assignments-assignment_id-saved"></a>
##### POST /v1/endpoint-assignments/{assignment_id}/saved

Saved Assignment

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Parameters**
| Param | In | Req | Notes |
| --- | --- | --- | --- |
| `assignment_id` | path | req | `string` (format: uuid) |

**Request**
Content-Type: `application/json`
Body: [EndpointDelegation](#model-endpointdelegation)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `body_utf8` |  |  | req | `string` |
| `platform_hotkey` |  |  | req | `string` |
| `signature_hex` |  |  | req | `string` |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [EndpointAssignmentSnapshot](#model-endpointassignmentsnapshot)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `response_json` |  |  | opt | [JsonObject-Output](#model-jsonobject-output) (nullable) |
| `status` |  |  | req | `string` (enum: [created, awaiting_callback, succeeded, endpoint_failed, platform_void]) |
| `work` |  |  | req | [EndpointExecutionWork](#model-endpointexecutionwork) |
|  | `delegation` |  | req | [EndpointDelegation](#model-endpointdelegation) |
|  |  | `body_utf8` | req | `string` |
|  |  | `platform_hotkey` | req | `string` |
|  |  | `signature_hex` | req | `string` |
|  | `input_manifest_token` |  | opt | `string` (nullable) |
|  | `input_manifest_url` |  | opt | `string` (nullable) |
|  | `query` |  | req | [Query](#model-query) |
|  |  | `fast` | opt | `boolean` (default: False) |
|  |  | `output_schema` | opt | [JsonObject-Input](#model-jsonobject-input) (nullable) |
|  |  | `text` | req | `string` |

`401` Missing or invalid authentication.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |

`403` Assignment operation is not authorized.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |

`404` Assignment not found.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |

`413` Request body exceeds the size limit.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |

`422` Invalid assignment path, request body, or binding.
Content-Type: `application/json`
Body: anyOf: `object` OR `object`

(no documented fields)

`503` Endpoint execution is unavailable.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |


#### search

<a id="endpoint-post-v1-endpoint-assignments-assignment_id-search"></a>
##### POST /v1/endpoint-assignments/{assignment_id}/search

Execute Search

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Headers**
| Header | Req | Notes |
| --- | --- | --- |
| `X-Provider-Api-Key` | req | `string` — Required transient provider credential; missing or empty values return 401. Platform does not persist it. |

**Parameters**
| Param | In | Req | Notes |
| --- | --- | --- | --- |
| `assignment_id` | path | req | `string` (format: uuid) |

**Request**
Content-Type: `application/json`
Body: [EndpointSearchRequest](#model-endpointsearchrequest)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `args` |  |  | opt | array[[EndpointSearchRequestJsonValue](#model-endpointsearchrequestjsonvalue)] |
| `kwargs` |  |  | opt | [EndpointSearchRequestJsonObject](#model-endpointsearchrequestjsonobject) |
| `provider` |  |  | req | `string` |
| `receipt_id` |  |  | req | `string` |
| `tool` |  |  | req | [EndpointSearchRequestEndpointSearchTool](#model-endpointsearchrequestendpointsearchtool) |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [EndpointSearchResponse](#model-endpointsearchresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `receipt_id` |  |  | req | `string` |
| `response` |  |  | req | [JsonObject-Input](#model-jsonobject-input) |
| `results` |  |  | req | array[[EndpointSearchResult](#model-endpointsearchresult)] |
|  | `note` |  | opt | `string` (nullable) |
|  | `result_id` |  | req | `string` |
|  | `title` |  | opt | `string` (nullable) |
|  | `url` |  | req | `string` |

`400` Search rejected or provider execution failed.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |

`401` Missing or invalid authentication.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |

`403` Assignment search is not authorized.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |

`404` Assignment not found.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |

`413` Request body exceeds the size limit.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |

`422` Invalid assignment path, request body, or binding.
Content-Type: `application/json`
Body: anyOf: `object` OR `object`

(no documented fields)

`503` Endpoint execution is unavailable.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |


#### start

<a id="endpoint-post-v1-endpoint-assignments-assignment_id-start"></a>
##### POST /v1/endpoint-assignments/{assignment_id}/start

Accept Start

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Parameters**
| Param | In | Req | Notes |
| --- | --- | --- | --- |
| `assignment_id` | path | req | `string` (format: uuid) |

**Request**
Content-Type: `application/json`
Body: [EndpointStartReport](#model-endpointstartreport)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `delegation` |  |  | req | [EndpointStartReportEndpointDelegation](#model-endpointstartreportendpointdelegation) |
|  | `body_utf8` |  | req | `string` |
|  | `platform_hotkey` |  | req | `string` |
|  | `signature_hex` |  | req | `string` |
| `proposed_start` |  |  | req | `string` (format: date-time) |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [EndpointExecutionWork](#model-endpointexecutionwork)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `delegation` |  |  | req | [EndpointDelegation](#model-endpointdelegation) |
|  | `body_utf8` |  | req | `string` |
|  | `platform_hotkey` |  | req | `string` |
|  | `signature_hex` |  | req | `string` |
| `input_manifest_token` |  |  | opt | `string` (nullable) |
| `input_manifest_url` |  |  | opt | `string` (nullable) |
| `query` |  |  | req | [Query](#model-query) |
|  | `fast` |  | opt | `boolean` (default: False) |
|  | `output_schema` |  | opt | [JsonObject-Input](#model-jsonobject-input) (nullable) |
|  | `text` |  | req | `string` |

`401` Missing or invalid authentication.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |

`403` Assignment operation is not authorized.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |

`404` Assignment not found.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |

`413` Request body exceeds the size limit.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |

`422` Invalid assignment path, request body, or binding.
Content-Type: `application/json`
Body: anyOf: `object` OR `object`

(no documented fields)

`503` Endpoint execution is unavailable.
Content-Type: `application/json`
Body: `object`

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | req | `string` |



## feeds

### search

<a id="endpoint-post-v1-feeds-search"></a>
#### POST /v1/feeds/search

Search for similar indexed feed items, optionally scoped to strict prior items.

**Auth**: Google Bearer (`Authorization: Bearer <google_id_token>`) OR Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`) OR BrowserSessionCookie

**Request**
Content-Type: `application/json`
Body: [FeedSearchRequestModel](#model-feedsearchrequestmodel)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `enqueue_seq` |  |  | opt | `integer` (nullable) |
| `feed_id` |  |  | req | `string` (format: uuid) |
| `num_hit` |  |  | opt | `integer` (default: 20) |
| `search_queries` |  |  | req | array[`string`] |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [FeedSearchResponseModel](#model-feedsearchresponsemodel)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `hits` |  |  | req | array[[FeedSearchHitModel](#model-feedsearchhitmodel)] |
|  | `content_id` |  | req | `string` (format: uuid) |
|  | `content_review_rubric_result` |  | opt | [ExternalEvalResultModel](#model-externalevalresultmodel) (nullable) |
|  |  | `criteria` | req | array[[CriterionAssessmentModel](#model-criterionassessmentmodel)] |
|  |  | `overall_rationale` | opt | `string` (nullable) |
|  |  | `rubric_id` | req | `string` |
|  |  | `rubric_score` | req | `number` |
|  | `content_review_topic_gate` |  | opt | [TopicGateModel](#model-topicgatemodel) (nullable) |
|  |  | `criteria` | opt | array[[CriterionAssessmentModel](#model-criterionassessmentmodel)] (default: []) |
|  |  | `score` | opt | `number` (nullable) |
|  | `decision` |  | opt | `string` (nullable) |
|  | `enqueue_seq` |  | req | `integer` |
|  | `external_id` |  | req | `string` |
|  | `is_excluded` |  | opt | `boolean` (nullable) |
|  | `job_error_code` |  | opt | `string` (nullable) |
|  | `job_error_message` |  | opt | `string` (nullable) |
|  | `job_id` |  | req | `string` (format: uuid) |
|  | `job_status` |  | opt | `string` (nullable) |
|  | `provider` |  | req | `string` |
|  | `requested_at_epoch_ms` |  | req | `integer` |
|  | `score` |  | opt | `number` (nullable) |
|  | `text` |  | req | `string` |
|  | `url` |  | opt | `string` (nullable) |

`409` The Google identity requires explicit linking (`identity_link_required`).
Content-Type: `application/json`
Body: [ErrorResponse](#model-errorresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `billing` |  |  | opt | [ErrorBillingDTO](#model-errorbillingdto) (nullable) |
|  | `actual_cost_provider` |  | req | `string` (enum: [openrouter, ai_gateway, deepseek, cloudflare, octen, epochal]) |
|  | `actual_cost_usd` |  | req | `number` |
|  | `usage` |  | opt | [DecisionUsage](#model-decisionusage) (nullable) |
|  |  | `input_tokens` | opt | `integer` (nullable) |
|  |  | `output_tokens` | opt | `integer` (nullable) |
| `error_code` |  |  | req | `string` |
| `message` |  |  | req | `string` |

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |

`503` The Google identity provider is unavailable (`provider_unavailable`).
Content-Type: `application/json`
Body: [ErrorResponse](#model-errorresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `billing` |  |  | opt | [ErrorBillingDTO](#model-errorbillingdto) (nullable) |
|  | `actual_cost_provider` |  | req | `string` (enum: [openrouter, ai_gateway, deepseek, cloudflare, octen, epochal]) |
|  | `actual_cost_usd` |  | req | `number` |
|  | `usage` |  | opt | [DecisionUsage](#model-decisionusage) (nullable) |
|  |  | `input_tokens` | opt | `integer` (nullable) |
|  |  | `output_tokens` | opt | `integer` (nullable) |
| `error_code` |  |  | req | `string` |
| `message` |  |  | req | `string` |


### {feed_id}

#### tool

##### search

<a id="endpoint-post-v1-feeds-feed_id-tool-search"></a>
###### POST /v1/feeds/{feed_id}/tool/search

Provider-native simple search endpoint for feed-item grounding with optional enqueue boundary.

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`) OR ConfiguredApiKey

**Parameters**
| Param | In | Req | Notes |
| --- | --- | --- | --- |
| `feed_id` | path | req | `string` (format: uuid) |
| `enqueue_seq` | query | opt | `integer` (nullable) |

**Request**
Content-Type: `application/json`
Body: [_RepoSimpleSearchRequest](#model-_reposimplesearchrequest)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `query` |  |  | req | `string` |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: array[[_RepoSimpleSearchHit](#model-_reposimplesearchhit)]

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `snippet` |  |  | req | `string` |
| `uri` |  |  | req | `string` |

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |



## miner-config

<a id="endpoint-get-v1-miner-config"></a>
### GET /v1/miner-config

Read redacted miner provider credential status.

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [MinerConfigResponse](#model-minerconfigresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `miner_hotkey_ss58` |  |  | req | `string` |
| `provider_credentials` |  |  | req | `object` |
| `task_retry_count` |  |  | req | `integer` |
| `uid` |  |  | req | `integer` (nullable) |


<a id="endpoint-put-v1-miner-config"></a>
### PUT /v1/miner-config

Create or update one miner provider credential.

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Request**
Content-Type: `application/json`
Body: [MinerConfigPutRequest](#model-minerconfigputrequest)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `key` |  |  | req | `string` |
| `value` |  |  | req | `string` |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [MinerConfigResponse](#model-minerconfigresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `miner_hotkey_ss58` |  |  | req | `string` |
| `provider_credentials` |  |  | req | `object` |
| `task_retry_count` |  |  | req | `integer` |
| `uid` |  |  | req | `integer` (nullable) |

`409` This provider API key is already registered to another miner hotkey.
Content-Type: `application/json`
Body: [ErrorResponse](#model-errorresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `billing` |  |  | opt | [ErrorBillingDTO](#model-errorbillingdto) (nullable) |
|  | `actual_cost_provider` |  | req | `string` (enum: [openrouter, ai_gateway, deepseek, cloudflare, octen, epochal]) |
|  | `actual_cost_usd` |  | req | `number` |
|  | `usage` |  | opt | [DecisionUsage](#model-decisionusage) (nullable) |
|  |  | `input_tokens` | opt | `integer` (nullable) |
|  |  | `output_tokens` | opt | `integer` (nullable) |
| `error_code` |  |  | req | `string` |
| `message` |  |  | req | `string` |

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |


<a id="endpoint-delete-v1-miner-config"></a>
### DELETE /v1/miner-config

Delete one miner provider credential.

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Request**
Content-Type: `application/json`
Body: [MinerConfigDeleteRequest](#model-minerconfigdeleterequest)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `key` |  |  | req | `string` |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [MinerConfigResponse](#model-minerconfigresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `miner_hotkey_ss58` |  |  | req | `string` |
| `provider_credentials` |  |  | req | `object` |
| `task_retry_count` |  |  | req | `integer` |
| `uid` |  |  | req | `integer` (nullable) |

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |



## miner-task-batches

### batch

<a id="endpoint-post-v1-miner-task-batches-batch"></a>
#### POST /v1/miner-task-batches/batch

Subnet owner or platform admin API-key emergency recovery route. Each request force-creates a fresh batch, is not replay-safe, and fails fast with 409 while batch creation is already in progress or another batch is running. Returns once the unfinished batch and its immutable inputs are durable; the existing work sweep continues construction.

**Auth**: ConfiguredApiKey OR Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Request**
Content-Type: `application/json`
Body: [CreateBatchRequest](#model-createbatchrequest)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `champion_artifact_id` |  |  | opt | `string` (format: uuid; nullable) |
| `use_previous_task_dataset` |  |  | opt | `boolean` (default: False) |

**Responses**
`202` Successful Response
Content-Type: `application/json`
Body: [CreateBatchAcceptedResponse](#model-createbatchacceptedresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `batch_id` |  |  | req | `string` (format: uuid) |

`409` Batch creation already in progress or another batch is running.
Content-Type: `application/json`
Body: [ErrorResponse](#model-errorresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `billing` |  |  | opt | [ErrorBillingDTO](#model-errorbillingdto) (nullable) |
|  | `actual_cost_provider` |  | req | `string` (enum: [openrouter, ai_gateway, deepseek, cloudflare, octen, epochal]) |
|  | `actual_cost_usd` |  | req | `number` |
|  | `usage` |  | opt | [DecisionUsage](#model-decisionusage) (nullable) |
|  |  | `input_tokens` | opt | `integer` (nullable) |
|  |  | `output_tokens` | opt | `integer` (nullable) |
| `error_code` |  |  | req | `string` |
| `message` |  |  | req | `string` |

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |


#### {batch_id}

<a id="endpoint-get-v1-miner-task-batches-batch-batch_id"></a>
##### GET /v1/miner-task-batches/batch/{batch_id}

Fetch a previously created miner-task batch.

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Parameters**
| Param | In | Req | Notes |
| --- | --- | --- | --- |
| `batch_id` | path | req | `string` (format: uuid) |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [MinerTaskBatchModel](#model-minertaskbatchmodel)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `artifacts` |  |  | req | array[[MinerTaskBatchArtifactModel](#model-minertaskbatchartifactmodel)] |
|  | `artifact_id` |  | req | `string` (format: uuid) |
|  | `content_hash` |  | req | `string` |
|  | `miner_hotkey_ss58` |  | req | `string` |
|  | `size_bytes` |  | req | `integer` |
|  | `submitted_at` |  | req | `string` (format: date-time) |
|  | `task_retry_count` |  | req | `integer` |
|  | `uid` |  | req | `integer` |
| `batch_id` |  |  | req | `string` (format: uuid) |
| `champion_artifact_id` |  |  | req | `string` (format: uuid; nullable) |
| `completed_at` |  |  | opt | `string` (format: date-time; nullable) |
| `created_at` |  |  | req | `string` (format: date-time) |
| `cutoff_at` |  |  | req | `string` (format: date-time) |
| `failed_at` |  |  | opt | `string` (format: date-time; nullable) |
| `tasks` |  |  | req | array[[MinerTask](#model-minertask)] |
|  | `budget_usd` |  | opt | `number` (default: 0.5) |
|  | `query` |  | req | [Query](#model-query) |
|  |  | `fast` | opt | `boolean` (default: False) |
|  |  | `output_schema` | opt | [JsonObject-Input](#model-jsonobject-input) (nullable) |
|  |  | `text` | req | `string` |
|  | `reference_answer` |  | req | [ReferenceAnswer](#model-referenceanswer) |
|  |  | `citations` | opt | array[[AnswerCitation](#model-answercitation) (nullable)] (nullable) |
|  |  | `note` | opt | `string` (nullable) |
|  |  | `rubric` | opt | [ReferenceAnswerRubric](#model-referenceanswerrubric) (nullable) |
|  |  | `text` | req | `string` |
|  | `task_id` |  | req | `string` (format: uuid) |
|  | `timeout_seconds` |  | opt | `integer` (default: 300) |

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |


### {batch_id}

#### artifacts

##### {artifact_id}

<a id="endpoint-get-v1-miner-task-batches-batch_id-artifacts-artifact_id"></a>
###### GET /v1/miner-task-batches/{batch_id}/artifacts/{artifact_id}

Download a stored script artifact for a batch.

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Parameters**
| Param | In | Req | Notes |
| --- | --- | --- | --- |
| `batch_id` | path | req | `string` (format: uuid) |
| `artifact_id` | path | req | `string` (format: uuid) |

**Responses**
`200` Successful Response

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |



## miner-task-work

### executions

<a id="endpoint-post-v2-miner-task-work-executions"></a>
#### POST /v2/miner-task-work/executions

Submit completed platform-owned miner-task execution evidence for the caller validator.

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Request**
Content-Type: `application/json`
Body: [MinerTaskWorkExecutionsRequest](#model-minertaskworkexecutionsrequest)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `executions` |  |  | opt | array[[MinerTaskWorkExecutionEnvelope](#model-minertaskworkexecutionenvelope)] (default: []) |
|  | `artifact_id` |  | req | `string` (format: uuid) |
|  | `attempt_number` |  | req | `integer` |
|  | `batch_id` |  | req | `string` (format: uuid) |
|  | `execution_completed_at` |  | req | `string` (format: date-time) |
|  | `execution_log` |  | opt | array[[ToolCall-Input](#model-toolcall-input)] (default: []) |
|  |  | `details` | req | [ToolCallDetails-Input](#model-toolcalldetails-input) |
|  |  | `issued_at` | req | `string` (format: date-time) |
|  |  | `outcome` | req | [ToolCallOutcome](#model-toolcalloutcome) |
|  |  | `receipt_id` | req | `string` |
|  |  | `session_id` | req | `string` (format: uuid) |
|  |  | `tool` | req | `string` (enum: [search_web, search_ai, fetch_page, embed_text, rerank, decision_query, llm_chat, test_tool, tooling_info]) |
|  |  | `uid` | req | `integer` |
|  | `miner_hotkey_ss58` |  | req | `string` |
|  | `response` |  | req | [Response](#model-response) |
|  |  | `citations` | opt | array[[AnswerCitation](#model-answercitation) (nullable)] (nullable) |
|  |  | `note` | opt | `string` (nullable) |
|  |  | `output` | opt | [JsonValue-Input](#model-jsonvalue-input) (nullable) |
|  |  | `text` | opt | `string` (nullable) |
|  | `session` |  | req | [SessionModel](#model-sessionmodel) |
|  |  | `expires_at` | req | `string` |
|  |  | `issued_at` | req | `string` |
|  |  | `session_id` | req | `string` (format: uuid) |
|  |  | `status` | req | `string` |
|  |  | `uid` | req | `integer` |
|  | `started_at` |  | req | `string` (format: date-time) |
|  | `task_id` |  | req | `string` (format: uuid) |
|  | `total_tool_usage` |  | req | [ToolUsageSummary](#model-toolusagesummary) |
|  |  | `actual_cost_by_provider` | opt | `object` |
|  |  | `actual_total_cost_usd` | opt | `number` (nullable) |
|  |  | `decision_reference_cost_by_provider` | opt | `object` |
|  |  | `embedding` | opt | [EmbeddingToolUsageSummary](#model-embeddingtoolusagesummary) |
|  |  | `embedding_cost` | opt | `number` (default: 0.0) |
|  |  | `llm` | opt | [LlmUsageSummary](#model-llmusagesummary) |
|  |  | `llm_cost` | opt | `number` (default: 0.0) |
|  |  | `reference_cost_by_provider` | opt | `object` |
|  |  | `reference_total_cost_usd` | opt | `number` (default: 0.0) |
|  |  | `rerank_reference_cost_by_provider` | opt | `object` |
|  |  | `search_tool` | opt | [SearchToolUsageSummary](#model-searchtoolusagesummary) |
|  |  | `search_tool_cost` | opt | `number` (default: 0.0) |
|  | `trace` |  | opt | [EvaluationTrace](#model-evaluationtrace) (nullable) |
|  |  | `entrypoint_invocation_ms` | opt | `number` (nullable) |
|  |  | `orchestration_ms` | opt | `number` (nullable) |
|  |  | `scoring_judge_attempt_count` | opt | `integer` (nullable) |
|  |  | `scoring_judge_duration_ms` | opt | `number` (nullable) |
|  |  | `scoring_judge_retry_count` | opt | `integer` (nullable) |
|  |  | `scoring_judge_retry_reasons` | opt | array[`string`] (default: []) |
|  |  | `scoring_judge_selected_routes` | opt | array[`string`] (default: []) |
|  |  | `scoring_judge_status` | opt | `string` (enum: [ok, exhausted, failed]; nullable) |
|  |  | `scoring_ms` | opt | `number` (nullable) |
|  | `uid` |  | req | `integer` |
|  | `usage` |  | req | [UsageModel](#model-usagemodel) |
|  |  | `by_provider` | opt | `object` |
|  |  | `call_count` | req | `integer` |
|  |  | `total_completion_tokens` | req | `integer` |
|  |  | `total_prompt_tokens` | req | `integer` |
|  |  | `total_tokens` | req | `integer` |
|  | `validator_session_id` |  | req | `string` (format: uuid) |
| `owner_generation` |  |  | opt | `integer` (nullable) |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [MinerTaskWorkExecutionsResponse](#model-minertaskworkexecutionsresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `executions` |  |  | opt | array[[MinerTaskWorkExecutionItemResponse](#model-minertaskworkexecutionitemresponse)] (default: []) |
|  | `artifact_id` |  | req | `string` (format: uuid) |
|  | `attempt_number` |  | req | `integer` |
|  | `batch_id` |  | req | `string` (format: uuid) |
|  | `canonical` |  | req | `boolean` |
|  | `outcome` |  | req | [MinerTaskResultOutcome](#model-minertaskresultoutcome) |
|  | `reason` |  | opt | `string` (nullable) |
|  | `reason_code` |  | opt | [MinerTaskResultReasonCode](#model-minertaskresultreasoncode) (nullable) |
|  | `task_id` |  | req | `string` (format: uuid) |
| `server_time` |  |  | req | `string` (format: date-time) |

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |


### input-manifests

#### {task_id}

<a id="endpoint-get-v2-miner-task-work-input-manifests-task_id"></a>
##### GET /v2/miner-task-work/input-manifests/{task_id}

Input Manifest

**Auth**: InputManifestBearer

**Parameters**
| Param | In | Req | Notes |
| --- | --- | --- | --- |
| `task_id` | path | req | `string` (format: uuid) |

**Responses**
`200` One JSON file record per line (filename, size_bytes, sha256, download_url), followed by a final record containing count.
Content-Type: `application/x-ndjson`
Body: `string`

(no documented fields)

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |


### results

<a id="endpoint-post-v2-miner-task-work-results"></a>
#### POST /v2/miner-task-work/results

Submit final scored platform-owned miner-task results for the caller validator.

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Request**
Content-Type: `application/json`
Body: [MinerTaskWorkResultsRequest](#model-minertaskworkresultsrequest)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `owner_generation` |  |  | opt | `integer` (nullable) |
| `results` |  |  | opt | array[[MinerTaskWorkResultEnvelope](#model-minertaskworkresultenvelope)] (default: []) |
|  | `artifact_id` |  | req | `string` (format: uuid) |
|  | `attempt_number` |  | req | `integer` |
|  | `batch_id` |  | req | `string` (format: uuid) |
|  | `result` |  | opt | [MinerTaskRunRequest](#model-minertaskrunrequest) (nullable) |
|  |  | `batch_id` | req | `string` (format: uuid) |
|  |  | `execution_log` | opt | array[[ToolCall-Input](#model-toolcall-input)] (default: []) |
|  |  | `run` | req | [MinerTaskRunSection](#model-minertaskrunsection) |
|  |  | `score` | opt | `number` (nullable) |
|  |  | `session` | req | [SessionModel](#model-sessionmodel) |
|  |  | `specifics` | req | [EvaluationDetails](#model-evaluationdetails) |
|  |  | `usage` | req | [UsageModel](#model-usagemodel) |
|  | `task_id` |  | req | `string` (format: uuid) |
|  | `terminal_attempt` |  | req | [MinerTaskAttemptAuditPayload](#model-minertaskattemptauditpayload) |
|  |  | `artifact_id` | req | `string` (format: uuid) |
|  |  | `attempt_number` | req | `integer` |
|  |  | `batch_id` | req | `string` (format: uuid) |
|  |  | `delivery_failure_detail` | opt | [FailureDetailPayload](#model-failuredetailpayload) (nullable) |
|  |  | `diagnostics` | opt | [MinerTaskAttemptDiagnosticsPayload](#model-minertaskattemptdiagnosticspayload) (nullable) |
|  |  | `error_code` | opt | `string` (nullable) |
|  |  | `error_summary_code` | opt | `string` (nullable) |
|  |  | `execution_log` | opt | array[[ToolCall-Input](#model-toolcall-input)] (default: []) |
|  |  | `finished_at` | req | `string` (format: date-time) |
|  |  | `max_attempts` | req | `integer` |
|  |  | `miner_hotkey_ss58` | req | `string` |
|  |  | `retry_decision` | req | [MinerTaskAttemptRetryDecision](#model-minertaskattemptretrydecision) |
|  |  | `started_at` | req | `string` (format: date-time) |
|  |  | `status` | req | [MinerTaskAttemptStatus](#model-minertaskattemptstatus) |
|  |  | `task_id` | req | `string` (format: uuid) |
|  |  | `terminal_effect` | req | [MinerTaskAttemptTerminalEffect](#model-minertaskattemptterminaleffect) (nullable) |
|  |  | `uid` | req | `integer` |
|  |  | `validator_session_id` | req | `string` (format: uuid) |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [MinerTaskWorkResultsResponse](#model-minertaskworkresultsresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `results` |  |  | opt | array[[MinerTaskWorkResultItemResponse](#model-minertaskworkresultitemresponse)] (default: []) |
|  | `artifact_id` |  | req | `string` (format: uuid) |
|  | `attempt_number` |  | req | `integer` |
|  | `batch_id` |  | req | `string` (format: uuid) |
|  | `canonical` |  | req | `boolean` |
|  | `outcome` |  | req | [MinerTaskResultOutcome](#model-minertaskresultoutcome) |
|  | `reason` |  | opt | `string` (nullable) |
|  | `reason_code` |  | opt | [MinerTaskResultReasonCode](#model-minertaskresultreasoncode) (nullable) |
|  | `task_id` |  | req | `string` (format: uuid) |
| `server_time` |  |  | req | `string` (format: date-time) |

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |


### scoreable-executions

<a id="endpoint-post-v2-miner-task-work-scoreable-executions"></a>
#### POST /v2/miner-task-work/scoreable-executions

Return accepted miner-task executions that still need final scoring.

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Request**
Content-Type: `application/json`
Body: [MinerTaskWorkScoreableExecutionsRequest](#model-minertaskworkscoreableexecutionsrequest)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `active_scoring` |  |  | opt | array[[MinerTaskAttemptIdentityPayload](#model-minertaskattemptidentitypayload)] (default: []) |
|  | `artifact_id` |  | req | `string` (format: uuid) |
|  | `attempt_number` |  | req | `integer` |
|  | `batch_id` |  | req | `string` (format: uuid) |
|  | `task_id` |  | req | `string` (format: uuid) |
|  | `validator_session_id` |  | opt | `string` (format: uuid; nullable) |
| `limit` |  |  | req | `integer` |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [MinerTaskWorkScoreableExecutionsResponse](#model-minertaskworkscoreableexecutionsresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `executions` |  |  | opt | array[[MinerTaskWorkScoreableExecutionPayload](#model-minertaskworkscoreableexecutionpayload)] (default: []) |
|  | `artifact` |  | req | [MinerTaskWorkArtifactPayload](#model-minertaskworkartifactpayload) |
|  |  | `artifact_id` | req | `string` (format: uuid) |
|  |  | `content_hash` | req | `string` |
|  |  | `miner_hotkey_ss58` | opt | `string` (nullable) |
|  |  | `size_bytes` | req | `integer` |
|  |  | `uid` | req | `integer` |
|  | `attempt_number` |  | req | `integer` |
|  | `batch_id` |  | req | `string` (format: uuid) |
|  | `execution_completed_at` |  | req | `string` (format: date-time) |
|  | `max_attempts` |  | req | `integer` |
|  | `miner_hotkey_ss58` |  | req | `string` |
|  | `response` |  | req | [Response](#model-response) (nullable) |
|  |  | `citations` | opt | array[[AnswerCitation](#model-answercitation) (nullable)] (nullable) |
|  |  | `note` | opt | `string` (nullable) |
|  |  | `output` | opt | [JsonValue-Input](#model-jsonvalue-input) (nullable) |
|  |  | `text` | opt | `string` (nullable) |
|  | `scoring_contract` |  | opt | `string` (enum: [native-v1, f1-deep-v1]; default: native-v1) |
|  | `session` |  | req | [SessionModel](#model-sessionmodel) |
|  |  | `expires_at` | req | `string` |
|  |  | `issued_at` | req | `string` |
|  |  | `session_id` | req | `string` (format: uuid) |
|  |  | `status` | req | `string` |
|  |  | `uid` | req | `integer` |
|  | `started_at` |  | req | `string` (format: date-time) |
|  | `task` |  | req | [MinerTask](#model-minertask) |
|  |  | `budget_usd` | opt | `number` (default: 0.5) |
|  |  | `query` | req | [Query](#model-query) |
|  |  | `reference_answer` | req | [ReferenceAnswer](#model-referenceanswer) |
|  |  | `task_id` | req | `string` (format: uuid) |
|  |  | `timeout_seconds` | opt | `integer` (default: 300) |
|  | `total_tool_usage` |  | req | [ToolUsageSummary](#model-toolusagesummary) |
|  |  | `actual_cost_by_provider` | opt | `object` |
|  |  | `actual_total_cost_usd` | opt | `number` (nullable) |
|  |  | `decision_reference_cost_by_provider` | opt | `object` |
|  |  | `embedding` | opt | [EmbeddingToolUsageSummary](#model-embeddingtoolusagesummary) |
|  |  | `embedding_cost` | opt | `number` (default: 0.0) |
|  |  | `llm` | opt | [LlmUsageSummary](#model-llmusagesummary) |
|  |  | `llm_cost` | opt | `number` (default: 0.0) |
|  |  | `reference_cost_by_provider` | opt | `object` |
|  |  | `reference_total_cost_usd` | opt | `number` (default: 0.0) |
|  |  | `rerank_reference_cost_by_provider` | opt | `object` |
|  |  | `search_tool` | opt | [SearchToolUsageSummary](#model-searchtoolusagesummary) |
|  |  | `search_tool_cost` | opt | `number` (default: 0.0) |
|  | `trace` |  | opt | [EvaluationTrace](#model-evaluationtrace) (nullable) |
|  |  | `entrypoint_invocation_ms` | opt | `number` (nullable) |
|  |  | `orchestration_ms` | opt | `number` (nullable) |
|  |  | `scoring_judge_attempt_count` | opt | `integer` (nullable) |
|  |  | `scoring_judge_duration_ms` | opt | `number` (nullable) |
|  |  | `scoring_judge_retry_count` | opt | `integer` (nullable) |
|  |  | `scoring_judge_retry_reasons` | opt | array[`string`] (default: []) |
|  |  | `scoring_judge_selected_routes` | opt | array[`string`] (default: []) |
|  |  | `scoring_judge_status` | opt | `string` (enum: [ok, exhausted, failed]; nullable) |
|  |  | `scoring_ms` | opt | `number` (nullable) |
|  | `uid` |  | req | `integer` |
|  | `usage` |  | req | [UsageModel](#model-usagemodel) |
|  |  | `by_provider` | opt | `object` |
|  |  | `call_count` | req | `integer` |
|  |  | `total_completion_tokens` | req | `integer` |
|  |  | `total_prompt_tokens` | req | `integer` |
|  |  | `total_tokens` | req | `integer` |
|  | `validator_session_id` |  | req | `string` (format: uuid) |
| `server_time` |  |  | req | `string` (format: date-time) |

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |


### tasks

<a id="endpoint-post-v2-miner-task-work-tasks"></a>
#### POST /v2/miner-task-work/tasks

Return the next platform-owned miner-task attempts for the caller validator.

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Request**
Content-Type: `application/json`
Body: [MinerTaskWorkTasksRequest](#model-minertaskworktasksrequest)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `active_attempts` |  |  | opt | array[[MinerTaskAttemptIdentityPayload](#model-minertaskattemptidentitypayload)] (default: []) |
|  | `artifact_id` |  | req | `string` (format: uuid) |
|  | `attempt_number` |  | req | `integer` |
|  | `batch_id` |  | req | `string` (format: uuid) |
|  | `task_id` |  | req | `string` (format: uuid) |
|  | `validator_session_id` |  | opt | `string` (format: uuid; nullable) |
| `max_active_artifacts` |  |  | req | `integer` |
| `owner_generation` |  |  | opt | `integer` (nullable) |
| `target_concurrency` |  |  | req | `integer` |
| `worker_instance_id` |  |  | opt | `string` (format: uuid; nullable) |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [MinerTaskWorkTasksResponse](#model-minertaskworktasksresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `owner_generation` |  |  | opt | `integer` (default: 0) |
| `server_time` |  |  | req | `string` (format: date-time) |
| `tasks` |  |  | opt | array[[MinerTaskWorkAssignmentPayload](#model-minertaskworkassignmentpayload)] (default: []) |
|  | `artifact` |  | req | [MinerTaskWorkArtifactPayload](#model-minertaskworkartifactpayload) |
|  |  | `artifact_id` | req | `string` (format: uuid) |
|  |  | `content_hash` | req | `string` |
|  |  | `miner_hotkey_ss58` | opt | `string` (nullable) |
|  |  | `size_bytes` | req | `integer` |
|  |  | `uid` | req | `integer` |
|  | `assignment_token` |  | req | `string` |
|  | `attempt_number` |  | req | `integer` |
|  | `batch_id` |  | req | `string` (format: uuid) |
|  | `input_manifest_grant` |  | opt | `string` (nullable) |
|  | `max_attempts` |  | req | `integer` |
|  | `task` |  | req | [MinerTaskExecutionInput](#model-minertaskexecutioninput) |
|  |  | `budget_usd` | opt | `number` (default: 0.5) |
|  |  | `query` | req | [Query](#model-query) |
|  |  | `task_id` | req | `string` (format: uuid) |
|  |  | `timeout_seconds` | opt | `integer` (default: 300) |

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |



## miners

### register

<a id="endpoint-post-v1-miners-register"></a>
#### POST /v1/miners/register

Register Miner

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Request**
Content-Type: `application/json`
Body: [RegisterMinerRequest](#model-registerminerrequest)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `block_at_registration` |  |  | opt | `integer` (nullable) |
| `nonce` |  |  | req | `string` |
| `timestamp` |  |  | req | `string` (format: date-time) |
| `url` |  |  | req | `string` |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [RegisterMinerResponse](#model-registerminerresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `miner_id` |  |  | req | `string` (format: uuid) |
| `miner_registration_id` |  |  | req | `string` (format: uuid) |
| `url` |  |  | req | `string` |

`401` Missing or invalid Bittensor authentication.
Content-Type: `application/json`
Body: [ErrorResponse](#model-errorresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `billing` |  |  | opt | [ErrorBillingDTO](#model-errorbillingdto) (nullable) |
|  | `actual_cost_provider` |  | req | `string` (enum: [openrouter, ai_gateway, deepseek, cloudflare, octen, epochal]) |
|  | `actual_cost_usd` |  | req | `number` |
|  | `usage` |  | opt | [DecisionUsage](#model-decisionusage) (nullable) |
|  |  | `input_tokens` | opt | `integer` (nullable) |
|  |  | `output_tokens` | opt | `integer` (nullable) |
| `error_code` |  |  | req | `string` |
| `message` |  |  | req | `string` |

`403` Hotkey is not in accepted membership.
Content-Type: `application/json`
Body: [ErrorResponse](#model-errorresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `billing` |  |  | opt | [ErrorBillingDTO](#model-errorbillingdto) (nullable) |
|  | `actual_cost_provider` |  | req | `string` (enum: [openrouter, ai_gateway, deepseek, cloudflare, octen, epochal]) |
|  | `actual_cost_usd` |  | req | `number` |
|  | `usage` |  | opt | [DecisionUsage](#model-decisionusage) (nullable) |
|  |  | `input_tokens` | opt | `integer` (nullable) |
|  |  | `output_tokens` | opt | `integer` (nullable) |
| `error_code` |  |  | req | `string` |
| `message` |  |  | req | `string` |

`409` Endpoint is already registered to another miner.
Content-Type: `application/json`
Body: [ErrorResponse](#model-errorresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `billing` |  |  | opt | [ErrorBillingDTO](#model-errorbillingdto) (nullable) |
|  | `actual_cost_provider` |  | req | `string` (enum: [openrouter, ai_gateway, deepseek, cloudflare, octen, epochal]) |
|  | `actual_cost_usd` |  | req | `number` |
|  | `usage` |  | opt | [DecisionUsage](#model-decisionusage) (nullable) |
|  |  | `input_tokens` | opt | `integer` (nullable) |
|  |  | `output_tokens` | opt | `integer` (nullable) |
| `error_code` |  |  | req | `string` |
| `message` |  |  | req | `string` |

`422` Request validation or endpoint registration failed.
Content-Type: `application/json`
Body: [ErrorResponse](#model-errorresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `billing` |  |  | opt | [ErrorBillingDTO](#model-errorbillingdto) (nullable) |
|  | `actual_cost_provider` |  | req | `string` (enum: [openrouter, ai_gateway, deepseek, cloudflare, octen, epochal]) |
|  | `actual_cost_usd` |  | req | `number` |
|  | `usage` |  | opt | [DecisionUsage](#model-decisionusage) (nullable) |
|  |  | `input_tokens` | opt | `integer` (nullable) |
|  |  | `output_tokens` | opt | `integer` (nullable) |
| `error_code` |  |  | req | `string` |
| `message` |  |  | req | `string` |

`429` The hotkey recently attempted registration.
Content-Type: `application/json`
Body: [ErrorResponse](#model-errorresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `billing` |  |  | opt | [ErrorBillingDTO](#model-errorbillingdto) (nullable) |
|  | `actual_cost_provider` |  | req | `string` (enum: [openrouter, ai_gateway, deepseek, cloudflare, octen, epochal]) |
|  | `actual_cost_usd` |  | req | `number` |
|  | `usage` |  | opt | [DecisionUsage](#model-decisionusage) (nullable) |
|  |  | `input_tokens` | opt | `integer` (nullable) |
|  |  | `output_tokens` | opt | `integer` (nullable) |
| `error_code` |  |  | req | `string` |
| `message` |  |  | req | `string` |

`503` Authentication or registration is temporarily unavailable.
Content-Type: `application/json`
Body: [ErrorResponse](#model-errorresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `billing` |  |  | opt | [ErrorBillingDTO](#model-errorbillingdto) (nullable) |
|  | `actual_cost_provider` |  | req | `string` (enum: [openrouter, ai_gateway, deepseek, cloudflare, octen, epochal]) |
|  | `actual_cost_usd` |  | req | `number` |
|  | `usage` |  | opt | [DecisionUsage](#model-decisionusage) (nullable) |
|  |  | `input_tokens` | opt | `integer` (nullable) |
|  |  | `output_tokens` | opt | `integer` (nullable) |
| `error_code` |  |  | req | `string` |
| `message` |  |  | req | `string` |


### scripts

<a id="endpoint-post-v1-miners-scripts"></a>
#### POST /v1/miners/scripts

Upload a miner script artifact (base64 + sha256) for later evaluation.

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Request**
Content-Type: `application/json`
Body: [UploadScriptRequest](#model-uploadscriptrequest)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `script_b64` |  |  | req | `string` |
| `sha256` |  |  | req | `string` |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [ScriptArtifactModel](#model-scriptartifactmodel)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `artifact_id` |  |  | req | `string` (format: uuid) |
| `content_hash` |  |  | req | `string` |
| `size_bytes` |  |  | req | `integer` |
| `submitted_at` |  |  | req | `string` (format: date-time) |
| `uid` |  |  | req | `integer` |

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |



## platform-tool-proxy

### grants

<a id="endpoint-post-v1-platform-tool-proxy-grants"></a>
#### POST /v1/platform-tool-proxy/grants

Create a short-lived platform-tool-proxy token for a validator-owned task attempt.

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Request**
Content-Type: `application/json`
Body: [PlatformToolProxyGrantRequest](#model-platformtoolproxygrantrequest)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `artifact_id` |  |  | req | `string` (format: uuid) |
| `assignment_token` |  |  | req | `string` |
| `attempt_number` |  |  | req | `integer` |
| `batch_id` |  |  | req | `string` (format: uuid) |
| `task_id` |  |  | req | `string` (format: uuid) |
| `validator_session_id` |  |  | req | `string` (format: uuid) |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [PlatformToolProxyGrantResponse](#model-platformtoolproxygrantresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `expires_at` |  |  | req | `string` (format: date-time) |
| `token` |  |  | req | `string` |

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |



## rating-comparisons

<a id="endpoint-get-v1-rating-comparisons"></a>
### GET /v1/rating-comparisons

Poll

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Parameters**
| Param | In | Req | Notes |
| --- | --- | --- | --- |
| `after` | query | opt | `string` (format: uuid; nullable) |
| `limit` | query | opt | `integer` (default: 100) |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [RatingWorkPage](#model-ratingworkpage)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `items` |  |  | req | array[[RatingWork](#model-ratingwork)] |
|  | `comparison_id` |  | req | `string` (format: uuid) |
|  | `first` |  | req | [EndpointAnswer](#model-endpointanswer) |
|  |  | `assignment_id` | req | `string` (format: uuid) |
|  |  | `callback_body_utf8` | req | `string` |
|  |  | `expected_hotkey` | req | `string` |
|  |  | `receipt_logs` | req | array[[EndpointReceipt](#model-endpointreceipt)] |
|  |  | `signature_hex` | req | `string` |
|  |  | `signed_callback_path` | req | `string` |
|  | `query` |  | req | [Query](#model-query) |
|  |  | `fast` | opt | `boolean` (default: False) |
|  |  | `output_schema` | opt | [JsonObject-Input](#model-jsonobject-input) (nullable) |
|  |  | `text` | req | `string` |
|  | `second` |  | req | [EndpointAnswer](#model-endpointanswer) |
|  |  | `assignment_id` | req | `string` (format: uuid) |
|  |  | `callback_body_utf8` | req | `string` |
|  |  | `expected_hotkey` | req | `string` |
|  |  | `receipt_logs` | req | array[[EndpointReceipt](#model-endpointreceipt)] |
|  |  | `signature_hex` | req | `string` |
|  |  | `signed_callback_path` | req | `string` |
| `next_after` |  |  | opt | `string` (format: uuid; nullable) |

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |


### admissions

<a id="endpoint-post-v1-rating-comparisons-admissions"></a>
#### POST /v1/rating-comparisons/admissions

Subnet owner or platform admin API-key command. Admits one normal evaluation request; the existing scheduler processes it in the background. Each successful call creates new work and is not replay-safe. Does not change randomized admission timing or force rating finalization.

**Auth**: ConfiguredApiKey OR Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Responses**
`202` Successful Response
Content-Type: `application/json`
Body: [RatingAdmissionAcceptedResponse](#model-ratingadmissionacceptedresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `request_id` |  |  | req | `string` (format: uuid) |

`401` Operator authorization is missing or malformed.
Content-Type: `application/json`
Body: [ErrorResponse](#model-errorresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `billing` |  |  | opt | [ErrorBillingDTO](#model-errorbillingdto) (nullable) |
|  | `actual_cost_provider` |  | req | `string` (enum: [openrouter, ai_gateway, deepseek, cloudflare, octen, epochal]) |
|  | `actual_cost_usd` |  | req | `number` |
|  | `usage` |  | opt | [DecisionUsage](#model-decisionusage) (nullable) |
|  |  | `input_tokens` | opt | `integer` (nullable) |
|  |  | `output_tokens` | opt | `integer` (nullable) |
| `error_code` |  |  | req | `string` |
| `message` |  |  | req | `string` |

`403` Operator authorization is invalid or not permitted.
Content-Type: `application/json`
Body: [ErrorResponse](#model-errorresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `billing` |  |  | opt | [ErrorBillingDTO](#model-errorbillingdto) (nullable) |
|  | `actual_cost_provider` |  | req | `string` (enum: [openrouter, ai_gateway, deepseek, cloudflare, octen, epochal]) |
|  | `actual_cost_usd` |  | req | `number` |
|  | `usage` |  | opt | [DecisionUsage](#model-decisionusage) (nullable) |
|  |  | `input_tokens` | opt | `integer` (nullable) |
|  |  | `output_tokens` | opt | `integer` (nullable) |
| `error_code` |  |  | req | `string` |
| `message` |  |  | req | `string` |

`503` Rating admission or authentication prerequisites are unavailable.
Content-Type: `application/json`
Body: [ErrorResponse](#model-errorresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `billing` |  |  | opt | [ErrorBillingDTO](#model-errorbillingdto) (nullable) |
|  | `actual_cost_provider` |  | req | `string` (enum: [openrouter, ai_gateway, deepseek, cloudflare, octen, epochal]) |
|  | `actual_cost_usd` |  | req | `number` |
|  | `usage` |  | opt | [DecisionUsage](#model-decisionusage) (nullable) |
|  |  | `input_tokens` | opt | `integer` (nullable) |
|  |  | `output_tokens` | opt | `integer` (nullable) |
| `error_code` |  |  | req | `string` |
| `message` |  |  | req | `string` |


### {comparison_id}

#### judgment

<a id="endpoint-post-v1-rating-comparisons-comparison_id-judgment"></a>
##### POST /v1/rating-comparisons/{comparison_id}/judgment

Submit

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Parameters**
| Param | In | Req | Notes |
| --- | --- | --- | --- |
| `comparison_id` | path | req | `string` (format: uuid) |

**Request**
Content-Type: `application/json`
Body: [RatingJudgment](#model-ratingjudgment)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `comparison_id` |  |  | req | `string` (format: uuid) |
| `quality_result` |  |  | req | `integer` (enum: [-1, 0, 1]) |
| `two_order_evidence` |  |  | req | [RatingJudgmentRatingQualityEvidence](#model-ratingjudgmentratingqualityevidence) |
|  | `evaluation_trace` |  | opt | [RatingJudgmentEvaluationTrace](#model-ratingjudgmentevaluationtrace) (nullable) |
|  |  | `entrypoint_invocation_ms` | opt | `number` (nullable) |
|  |  | `orchestration_ms` | opt | `number` (nullable) |
|  |  | `scoring_judge_attempt_count` | opt | `integer` (nullable) |
|  |  | `scoring_judge_duration_ms` | opt | `number` (nullable) |
|  |  | `scoring_judge_retry_count` | opt | `integer` (nullable) |
|  |  | `scoring_judge_retry_reasons` | opt | array[`string`] (default: []) |
|  |  | `scoring_judge_selected_routes` | opt | array[`string`] (default: []) |
|  |  | `scoring_judge_status` | opt | `string` (enum: [ok, exhausted, failed]; nullable) |
|  |  | `scoring_ms` | opt | `number` (nullable) |
|  | `first_order_preference` |  | req | `string` (enum: [first, second]) |
|  | `judge_usage` |  | req | [RatingJudgmentJudgeUsageSummary](#model-ratingjudgmentjudgeusagesummary) |
|  |  | `actual_cost_usd` | req | `number` (nullable) |
|  |  | `call_count` | req | `integer` |
|  |  | `completion_tokens` | req | `integer` |
|  |  | `models` | req | array[[RatingJudgmentJudgeModelUsage](#model-ratingjudgmentjudgemodelusage)] |
|  |  | `prompt_tokens` | req | `integer` |
|  |  | `reasoning_tokens` | req | `integer` |
|  |  | `total_tokens` | req | `integer` |
|  | `reasoning` |  | req | [RatingJudgmentScorerReasoning](#model-ratingjudgmentscorerreasoning) (nullable) |
|  |  | `reasoning_tokens` | opt | `integer` (nullable) |
|  |  | `text` | opt | `string` (nullable) |
|  | `second_order_preference` |  | req | `string` (enum: [first, second]) |

**Responses**
`204` Successful Response

`409` Judgment conflict; rating_judgment_already_accepted means a different result is final.

`413` Judgment body exceeds 1 MiB; evidence is rejected without truncation.

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |



## repo-search

### ensure-index

<a id="endpoint-post-v1-repo-search-ensure-index"></a>
#### POST /v1/repo-search/ensure-index

Ensure a repository index is available for repo tools.

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`) OR ConfiguredApiKey

**Request**
Content-Type: `application/json`
Body: [RepoSearchEnsureIndexRequestModel](#model-reposearchensureindexrequestmodel)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `commit_sha` |  |  | req | `string` |
| `repo_url` |  |  | req | `string` |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [StatusResponse](#model-statusresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `status` |  |  | req | `string` |

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |


### get-file

<a id="endpoint-post-v1-repo-search-get-file"></a>
#### POST /v1/repo-search/get-file

Fetch a markdown file from a repository snapshot.

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`) OR ConfiguredApiKey

**Request**
Content-Type: `application/json`
Body: [GetRepoFileRequest](#model-getrepofilerequest)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `commit_sha` |  |  | req | `string` |
| `end_line` |  |  | opt | `integer` (nullable) |
| `path` |  |  | req | `string` |
| `repo_url` |  |  | req | `string` |
| `start_line` |  |  | opt | `integer` (nullable) |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [GetRepoFileResponse](#model-getrepofileresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `data` |  |  | opt | array[[GetRepoFileResult](#model-getrepofileresult)] |
|  | `excerpt` |  | opt | `string` (nullable) |
|  | `path` |  | req | `string` |
|  | `text` |  | req | `string` |
|  | `title` |  | opt | `string` (nullable) |
|  | `url` |  | req | `string` |

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |


### search

<a id="endpoint-post-v1-repo-search-search"></a>
#### POST /v1/repo-search/search

Search markdown files in a repository snapshot.

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`) OR ConfiguredApiKey

**Request**
Content-Type: `application/json`
Body: [SearchRepoSearchRequest](#model-searchreposearchrequest)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `commit_sha` |  |  | req | `string` |
| `limit` |  |  | opt | `integer` (default: 10) |
| `path_glob` |  |  | opt | `string` (nullable) |
| `query` |  |  | req | `string` |
| `repo_url` |  |  | req | `string` |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [SearchRepoSearchResponse](#model-searchreposearchresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `data` |  |  | opt | array[[SearchRepoResult](#model-searchreporesult)] |
|  | `bm25` |  | opt | `number` (nullable) |
|  | `excerpt` |  | opt | `string` (nullable) |
|  | `path` |  | req | `string` |
|  | `title` |  | opt | `string` (nullable) |
|  | `url` |  | req | `string` |

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |


### tool

#### get-file

<a id="endpoint-post-v1-repo-search-tool-get-file"></a>
##### POST /v1/repo-search/tool/get-file

Provider-native simple search endpoint for full-file repo grounding.

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`) OR ConfiguredApiKey

**Parameters**
| Param | In | Req | Notes |
| --- | --- | --- | --- |
| `repo_url` | query | req | `string` |
| `commit_sha` | query | req | `string` |

**Request**
Content-Type: `application/json`
Body: [_RepoSimpleSearchRequest](#model-_reposimplesearchrequest)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `query` |  |  | req | `string` |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: array[[_RepoSimpleSearchHit](#model-_reposimplesearchhit)]

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `snippet` |  |  | req | `string` |
| `uri` |  |  | req | `string` |

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |


#### search

<a id="endpoint-post-v1-repo-search-tool-search"></a>
##### POST /v1/repo-search/tool/search

Provider-native simple search endpoint for repo-diff grounding.

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`) OR ConfiguredApiKey

**Parameters**
| Param | In | Req | Notes |
| --- | --- | --- | --- |
| `repo_url` | query | req | `string` |
| `commit_sha` | query | req | `string` |

**Request**
Content-Type: `application/json`
Body: [_RepoSimpleSearchRequest](#model-_reposimplesearchrequest)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `query` |  |  | req | `string` |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: array[[_RepoSimpleSearchHit](#model-_reposimplesearchhit)]

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `snippet` |  |  | req | `string` |
| `uri` |  |  | req | `string` |

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |



## validators

### register

<a id="endpoint-post-v1-validators-register"></a>
#### POST /v1/validators/register

Register (or refresh) the caller validator's base URL.

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Request**
Content-Type: `application/json`
Body: [RegisterValidatorRequest](#model-registervalidatorrequest)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `base_url` |  |  | req | `string` |
| `cgroup_probe` |  |  | opt | [CgroupProbeReport](#model-cgroupprobereport) (nullable) |
|  | `active_mode` |  | req | `string` (enum: [isolated, flat_fallback]) |
|  | `cgroup_driver` |  | opt | `string` (nullable) |
|  | `cgroup_version` |  | opt | `string` (nullable) |
|  | `checked_at` |  | req | `string` (format: date-time) |
|  | `cleanup` |  | req | `string` (enum: [succeeded, not_needed, unconfirmed]) |
|  | `cleanup_details` |  | opt | `string` (default: ) |
|  | `details` |  | opt | `string` (default: ) |
|  | `docker_api_version` |  | opt | `string` (nullable) |
|  | `docker_engine_version` |  | opt | `string` (nullable) |
|  | `isolation_label` |  | opt | `string` (nullable) |
|  | `probe_id` |  | req | `string` (format: uuid) |
|  | `query_memory_limits_mib` |  | req | array[`integer`] |
|  | `sandbox_image_id` |  | opt | `string` (nullable) |
|  | `stage` |  | req | `string` |
|  | `status` |  | req | `string` (enum: [succeeded, failed, skipped]) |
| `local_image_id` |  |  | opt | `string` (nullable) |
| `registry_digest` |  |  | opt | `string` (nullable) |
| `source_revision` |  |  | opt | `string` (nullable) |
| `storage_probe` |  |  | opt | [StorageProbeReport](#model-storageprobereport) (nullable) |
|  | `bytes_per_second` |  | req | `integer` |
|  | `checked_at` |  | req | `string` (format: date-time) |
|  | `cleanup` |  | req | `string` (enum: [succeeded, not_needed, unconfirmed]) |
|  | `cleanup_details` |  | opt | `string` (default: ) |
|  | `details` |  | opt | `string` (default: ) |
|  | `docker_api_version` |  | opt | `string` (nullable) |
|  | `docker_engine_version` |  | opt | `string` (nullable) |
|  | `image_bytes` |  | req | `integer` |
|  | `iops` |  | req | `integer` |
|  | `probe_id` |  | req | `string` (format: uuid) |
|  | `stage` |  | req | `string` |
|  | `status` |  | req | `string` (enum: [succeeded, failed]) |
| `validator_version` |  |  | opt | `string` (nullable) |

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [StatusResponse](#model-statusresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `status` |  |  | req | `string` |

`422` Validation Error
Content-Type: `application/json`
Body: [HTTPValidationError](#model-httpvalidationerror)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |



## weights

<a id="endpoint-get-v1-weights"></a>
### GET /v1/weights

Fetch the latest weights for the caller validator.

**Auth**: Bittensor-signed (`Authorization: Bittensor ss58="...",sig="..."`)

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [WeightsResponse](#model-weightsresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `champion_uid` |  |  | opt | `integer` (nullable) |
| `weights` |  |  | req | `object` |



## Misc

### healthz

<a id="endpoint-get-healthz"></a>
#### GET /healthz

Platform health check.

**Auth**: None.

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [StatusResponse](#model-statusresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `status` |  |  | req | `string` |


### readyz

<a id="endpoint-get-readyz"></a>
#### GET /readyz

Platform readiness check.

**Auth**: None.

**Responses**
`200` Successful Response
Content-Type: `application/json`
Body: [StatusResponse](#model-statusresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `status` |  |  | req | `string` |

`503` Platform is draining.
Content-Type: `application/json`
Body: [StatusResponse](#model-statusresponse)

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `status` |  |  | req | `string` |



## Models

<a id="model-_reposimplesearchhit"></a>
### Model: _RepoSimpleSearchHit

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `snippet` |  |  | req | `string` |
| `uri` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "snippet": {
      "title": "Snippet",
      "type": "string"
    },
    "uri": {
      "title": "Uri",
      "type": "string"
    }
  },
  "required": [
    "snippet",
    "uri"
  ],
  "title": "_RepoSimpleSearchHit",
  "type": "object"
}
```

</details>

<a id="model-_reposimplesearchrequest"></a>
### Model: _RepoSimpleSearchRequest

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `query` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "query": {
      "minLength": 1,
      "title": "Query",
      "type": "string"
    }
  },
  "required": [
    "query"
  ],
  "title": "_RepoSimpleSearchRequest",
  "type": "object"
}
```

</details>

<a id="model-answercitation"></a>
### Model: AnswerCitation

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `excerpts` |  |  | opt | array[[CitationExcerpt](#model-citationexcerpt)] (default: []) |
|  | `end` |  | opt | `integer` (nullable) |
|  | `start` |  | opt | `integer` (nullable) |
|  | `text` |  | req | `string` |
| `title` |  |  | opt | `string` (nullable) |
| `url` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "excerpts": {
      "default": [],
      "items": {
        "$ref": "#/components/schemas/CitationExcerpt"
      },
      "title": "Excerpts",
      "type": "array"
    },
    "title": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Title"
    },
    "url": {
      "minLength": 1,
      "title": "Url",
      "type": "string"
    }
  },
  "required": [
    "url"
  ],
  "title": "AnswerCitation",
  "type": "object"
}
```

</details>

<a id="model-cgroupprobereport"></a>
### Model: CgroupProbeReport

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `active_mode` |  |  | req | `string` (enum: [isolated, flat_fallback]) |
| `cgroup_driver` |  |  | opt | `string` (nullable) |
| `cgroup_version` |  |  | opt | `string` (nullable) |
| `checked_at` |  |  | req | `string` (format: date-time) |
| `cleanup` |  |  | req | `string` (enum: [succeeded, not_needed, unconfirmed]) |
| `cleanup_details` |  |  | opt | `string` (default: ) |
| `details` |  |  | opt | `string` (default: ) |
| `docker_api_version` |  |  | opt | `string` (nullable) |
| `docker_engine_version` |  |  | opt | `string` (nullable) |
| `isolation_label` |  |  | opt | `string` (nullable) |
| `probe_id` |  |  | req | `string` (format: uuid) |
| `query_memory_limits_mib` |  |  | req | array[`integer`] |
| `sandbox_image_id` |  |  | opt | `string` (nullable) |
| `stage` |  |  | req | `string` |
| `status` |  |  | req | `string` (enum: [succeeded, failed, skipped]) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "active_mode": {
      "enum": [
        "isolated",
        "flat_fallback"
      ],
      "title": "Active Mode",
      "type": "string"
    },
    "cgroup_driver": {
      "anyOf": [
        {
          "maxLength": 64,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Cgroup Driver"
    },
    "cgroup_version": {
      "anyOf": [
        {
          "maxLength": 32,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Cgroup Version"
    },
    "checked_at": {
      "format": "date-time",
      "title": "Checked At",
      "type": "string"
    },
    "cleanup": {
      "enum": [
        "succeeded",
        "not_needed",
        "unconfirmed"
      ],
      "title": "Cleanup",
      "type": "string"
    },
    "cleanup_details": {
      "default": "",
      "maxLength": 12000,
      "title": "Cleanup Details",
      "type": "string"
    },
    "details": {
      "default": "",
      "maxLength": 12000,
      "title": "Details",
      "type": "string"
    },
    "docker_api_version": {
      "anyOf": [
        {
          "maxLength": 128,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Docker Api Version"
    },
    "docker_engine_version": {
      "anyOf": [
        {
          "maxLength": 128,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Docker Engine Version"
    },
    "isolation_label": {
      "anyOf": [
        {
          "maxLength": 64,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Isolation Label"
    },
    "probe_id": {
      "format": "uuid",
      "title": "Probe Id",
      "type": "string"
    },
    "query_memory_limits_mib": {
      "items": {
        "exclusiveMinimum": 0.0,
        "type": "integer"
      },
      "maxItems": 10,
      "minItems": 1,
      "title": "Query Memory Limits Mib",
      "type": "array"
    },
    "sandbox_image_id": {
      "anyOf": [
        {
          "maxLength": 128,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Sandbox Image Id"
    },
    "stage": {
      "maxLength": 160,
      "title": "Stage",
      "type": "string"
    },
    "status": {
      "enum": [
        "succeeded",
        "failed",
        "skipped"
      ],
      "title": "Status",
      "type": "string"
    }
  },
  "required": [
    "probe_id",
    "checked_at",
    "status",
    "active_mode",
    "stage",
    "cleanup",
    "query_memory_limits_mib"
  ],
  "title": "CgroupProbeReport",
  "type": "object"
}
```

</details>

<a id="model-citationexcerpt"></a>
### Model: CitationExcerpt

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `end` |  |  | opt | `integer` (nullable) |
| `start` |  |  | opt | `integer` (nullable) |
| `text` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "description": "Exact source passage; unknown positions are retained only for legacy evidence.",
  "properties": {
    "end": {
      "anyOf": [
        {
          "exclusiveMinimum": 0.0,
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "title": "End"
    },
    "start": {
      "anyOf": [
        {
          "minimum": 0.0,
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "title": "Start"
    },
    "text": {
      "title": "Text",
      "type": "string"
    }
  },
  "required": [
    "text"
  ],
  "title": "CitationExcerpt",
  "type": "object"
}
```

</details>

<a id="model-citationmodel"></a>
### Model: CitationModel

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `note` |  |  | opt | `string` (nullable) |
| `title` |  |  | opt | `string` (nullable) |
| `url` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "note": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Note"
    },
    "title": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Title"
    },
    "url": {
      "title": "Url",
      "type": "string"
    }
  },
  "required": [
    "url"
  ],
  "title": "CitationModel",
  "type": "object"
}
```

</details>

<a id="model-competitioninputdownload"></a>
### Model: CompetitionInputDownload

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `download_url` |  |  | req | `string` |
| `filename` |  |  | req | `string` |
| `sha256` |  |  | req | `string` |
| `size_bytes` |  |  | req | `integer` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "download_url": {
      "minLength": 1,
      "title": "Download Url",
      "type": "string"
    },
    "filename": {
      "title": "Filename",
      "type": "string"
    },
    "sha256": {
      "pattern": "^[0-9a-f]{64}$",
      "title": "Sha256",
      "type": "string"
    },
    "size_bytes": {
      "maximum": 1073741824.0,
      "minimum": 0.0,
      "title": "Size Bytes",
      "type": "integer"
    }
  },
  "required": [
    "filename",
    "size_bytes",
    "sha256",
    "download_url"
  ],
  "title": "CompetitionInputDownload",
  "type": "object"
}
```

</details>

<a id="model-createbatchacceptedresponse"></a>
### Model: CreateBatchAcceptedResponse

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `batch_id` |  |  | req | `string` (format: uuid) |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "batch_id": {
      "format": "uuid",
      "title": "Batch Id",
      "type": "string"
    }
  },
  "required": [
    "batch_id"
  ],
  "title": "CreateBatchAcceptedResponse",
  "type": "object"
}
```

</details>

<a id="model-createbatchrequest"></a>
### Model: CreateBatchRequest

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `champion_artifact_id` |  |  | opt | `string` (format: uuid; nullable) |
| `use_previous_task_dataset` |  |  | opt | `boolean` (default: False) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "champion_artifact_id": {
      "anyOf": [
        {
          "format": "uuid",
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Champion Artifact Id"
    },
    "use_previous_task_dataset": {
      "default": false,
      "title": "Use Previous Task Dataset",
      "type": "boolean"
    }
  },
  "title": "CreateBatchRequest",
  "type": "object"
}
```

</details>

<a id="model-criterionassessmentmodel"></a>
### Model: CriterionAssessmentModel

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `aggregate_score` |  |  | req | `number` |
| `criterion_evaluations` |  |  | req | array[[CriterionEvaluationModel](#model-criterionevaluationmodel) (nullable)] |
|  | `citations` |  | opt | array[[CitationModel](#model-citationmodel)] (default: []) |
|  |  | `note` | opt | `string` (nullable) |
|  |  | `title` | opt | `string` (nullable) |
|  |  | `url` | req | `string` |
|  | `internal_metadata` |  | opt | `object` (nullable) |
|  | `justification` |  | req | `string` |
|  | `spans` |  | opt | array[[SpanModel](#model-spanmodel)] (default: []) |
|  |  | `end` | req | `integer` |
|  |  | `excerpt` | req | `string` |
|  |  | `start` | req | `integer` |
|  | `verdict` |  | req | `integer` |
| `criterion_id` |  |  | req | `string` |
| `verdict_options` |  |  | req | array[[VerdictOptionModel](#model-verdictoptionmodel)] |
|  | `description` |  | req | `string` |
|  | `value` |  | req | `integer` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "aggregate_score": {
      "title": "Aggregate Score",
      "type": "number"
    },
    "criterion_evaluations": {
      "items": {
        "anyOf": [
          {
            "$ref": "#/components/schemas/CriterionEvaluationModel"
          },
          {
            "type": "null"
          }
        ]
      },
      "title": "Criterion Evaluations",
      "type": "array"
    },
    "criterion_id": {
      "title": "Criterion Id",
      "type": "string"
    },
    "verdict_options": {
      "items": {
        "$ref": "#/components/schemas/VerdictOptionModel"
      },
      "title": "Verdict Options",
      "type": "array"
    }
  },
  "required": [
    "criterion_id",
    "verdict_options",
    "aggregate_score",
    "criterion_evaluations"
  ],
  "title": "CriterionAssessmentModel",
  "type": "object"
}
```

</details>

<a id="model-criterionevaluationmodel"></a>
### Model: CriterionEvaluationModel

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `citations` |  |  | opt | array[[CitationModel](#model-citationmodel)] (default: []) |
|  | `note` |  | opt | `string` (nullable) |
|  | `title` |  | opt | `string` (nullable) |
|  | `url` |  | req | `string` |
| `internal_metadata` |  |  | opt | `object` (nullable) |
| `justification` |  |  | req | `string` |
| `spans` |  |  | opt | array[[SpanModel](#model-spanmodel)] (default: []) |
|  | `end` |  | req | `integer` |
|  | `excerpt` |  | req | `string` |
|  | `start` |  | req | `integer` |
| `verdict` |  |  | req | `integer` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "citations": {
      "default": [],
      "items": {
        "$ref": "#/components/schemas/CitationModel"
      },
      "title": "Citations",
      "type": "array"
    },
    "internal_metadata": {
      "anyOf": [
        {
          "additionalProperties": true,
          "type": "object"
        },
        {
          "type": "null"
        }
      ],
      "title": "Internal Metadata"
    },
    "justification": {
      "title": "Justification",
      "type": "string"
    },
    "spans": {
      "default": [],
      "items": {
        "$ref": "#/components/schemas/SpanModel"
      },
      "title": "Spans",
      "type": "array"
    },
    "verdict": {
      "title": "Verdict",
      "type": "integer"
    }
  },
  "required": [
    "verdict",
    "justification"
  ],
  "title": "CriterionEvaluationModel",
  "type": "object"
}
```

</details>

<a id="model-decisionusage"></a>
### Model: DecisionUsage

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `input_tokens` |  |  | opt | `integer` (nullable) |
| `output_tokens` |  |  | opt | `integer` (nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "input_tokens": {
      "anyOf": [
        {
          "minimum": 0.0,
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "title": "Input Tokens"
    },
    "output_tokens": {
      "anyOf": [
        {
          "minimum": 0.0,
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "title": "Output Tokens"
    }
  },
  "title": "DecisionUsage",
  "type": "object"
}
```

</details>

<a id="model-embeddingtoolusagesummary"></a>
### Model: EmbeddingToolUsageSummary

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `actual_cost` |  |  | opt | `number` (nullable) |
| `call_count` |  |  | opt | `integer` (default: 0) |
| `cost` |  |  | opt | `number` (default: 0.0) |
| `reference_cost` |  |  | opt | `number` (default: 0.0) |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "actual_cost": {
      "anyOf": [
        {
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Actual Cost"
    },
    "call_count": {
      "default": 0,
      "title": "Call Count",
      "type": "integer"
    },
    "cost": {
      "default": 0.0,
      "title": "Cost",
      "type": "number"
    },
    "reference_cost": {
      "default": 0.0,
      "title": "Reference Cost",
      "type": "number"
    }
  },
  "title": "EmbeddingToolUsageSummary",
  "type": "object"
}
```

</details>

<a id="model-endpointanswer"></a>
### Model: EndpointAnswer

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `assignment_id` |  |  | req | `string` (format: uuid) |
| `callback_body_utf8` |  |  | req | `string` |
| `expected_hotkey` |  |  | req | `string` |
| `receipt_logs` |  |  | req | array[[EndpointReceipt](#model-endpointreceipt)] |
|  | `assignment_id` |  | req | `string` (format: uuid) |
|  | `issued_at` |  | req | `string` (format: date-time) |
|  | `receipt_id` |  | req | `string` |
|  | `results` |  | req | array[[SearchToolResult](#model-searchtoolresult)] |
|  |  | `index` | req | `integer` |
|  |  | `note` | opt | `string` (nullable) |
|  |  | `raw` | opt | [JsonValue-Output](#model-jsonvalue-output) (nullable) |
|  |  | `result_id` | req | `string` |
|  |  | `title` | opt | `string` (nullable) |
|  |  | `url` | opt | `string` (default: ) |
|  | `tool` |  | req | `string` (enum: [search_web, search_ai, fetch_page, embed_text, rerank, decision_query, llm_chat, test_tool, tooling_info]) |
| `signature_hex` |  |  | req | `string` |
| `signed_callback_path` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "assignment_id": {
      "format": "uuid",
      "title": "Assignment Id",
      "type": "string"
    },
    "callback_body_utf8": {
      "title": "Callback Body Utf8",
      "type": "string"
    },
    "expected_hotkey": {
      "minLength": 1,
      "title": "Expected Hotkey",
      "type": "string"
    },
    "receipt_logs": {
      "items": {
        "$ref": "#/components/schemas/EndpointReceipt"
      },
      "title": "Receipt Logs",
      "type": "array"
    },
    "signature_hex": {
      "minLength": 1,
      "title": "Signature Hex",
      "type": "string"
    },
    "signed_callback_path": {
      "pattern": "^/",
      "title": "Signed Callback Path",
      "type": "string"
    }
  },
  "required": [
    "assignment_id",
    "expected_hotkey",
    "callback_body_utf8",
    "signature_hex",
    "signed_callback_path",
    "receipt_logs"
  ],
  "title": "EndpointAnswer",
  "type": "object"
}
```

</details>

<a id="model-endpointassignmentsnapshot"></a>
### Model: EndpointAssignmentSnapshot

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `response_json` |  |  | opt | [JsonObject-Output](#model-jsonobject-output) (nullable) |
| `status` |  |  | req | `string` (enum: [created, awaiting_callback, succeeded, endpoint_failed, platform_void]) |
| `work` |  |  | req | [EndpointExecutionWork](#model-endpointexecutionwork) |
|  | `delegation` |  | req | [EndpointDelegation](#model-endpointdelegation) |
|  |  | `body_utf8` | req | `string` |
|  |  | `platform_hotkey` | req | `string` |
|  |  | `signature_hex` | req | `string` |
|  | `input_manifest_token` |  | opt | `string` (nullable) |
|  | `input_manifest_url` |  | opt | `string` (nullable) |
|  | `query` |  | req | [Query](#model-query) |
|  |  | `fast` | opt | `boolean` (default: False) |
|  |  | `output_schema` | opt | [JsonObject-Input](#model-jsonobject-input) (nullable) |
|  |  | `text` | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "response_json": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/JsonObject-Output"
        },
        {
          "type": "null"
        }
      ]
    },
    "status": {
      "enum": [
        "created",
        "awaiting_callback",
        "succeeded",
        "endpoint_failed",
        "platform_void"
      ],
      "title": "Status",
      "type": "string"
    },
    "work": {
      "$ref": "#/components/schemas/EndpointExecutionWork"
    }
  },
  "required": [
    "work",
    "status"
  ],
  "title": "EndpointAssignmentSnapshot",
  "type": "object"
}
```

</details>

<a id="model-endpointcallbackacknowledgement"></a>
### Model: EndpointCallbackAcknowledgement

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `durable_terminal_result` |  |  | req | [EndpointDurableTerminalResult](#model-endpointdurableterminalresult) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "durable_terminal_result": {
      "$ref": "#/components/schemas/EndpointDurableTerminalResult"
    }
  },
  "required": [
    "durable_terminal_result"
  ],
  "title": "EndpointCallbackAcknowledgement",
  "type": "object"
}
```

</details>

<a id="model-endpointdelegation"></a>
### Model: EndpointDelegation

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `body_utf8` |  |  | req | `string` |
| `platform_hotkey` |  |  | req | `string` |
| `signature_hex` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "description": "Original Platform-signed assignment authority, retained across validator retries.",
  "properties": {
    "body_utf8": {
      "maxLength": 12000,
      "minLength": 1,
      "title": "Body Utf8",
      "type": "string"
    },
    "platform_hotkey": {
      "minLength": 1,
      "title": "Platform Hotkey",
      "type": "string"
    },
    "signature_hex": {
      "maxLength": 128,
      "minLength": 128,
      "pattern": "^[0-9a-f]+$",
      "title": "Signature Hex",
      "type": "string"
    }
  },
  "required": [
    "platform_hotkey",
    "body_utf8",
    "signature_hex"
  ],
  "title": "EndpointDelegation",
  "type": "object"
}
```

</details>

<a id="model-endpointdurableterminalresult"></a>
### Model: EndpointDurableTerminalResult

(no documented fields)

<details>
<summary>JSON schema</summary>

```json
{
  "enum": [
    "persisted",
    "closed"
  ],
  "title": "EndpointDurableTerminalResult",
  "type": "string"
}
```

</details>

<a id="model-endpointexecutionwork"></a>
### Model: EndpointExecutionWork

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `delegation` |  |  | req | [EndpointDelegation](#model-endpointdelegation) |
|  | `body_utf8` |  | req | `string` |
|  | `platform_hotkey` |  | req | `string` |
|  | `signature_hex` |  | req | `string` |
| `input_manifest_token` |  |  | opt | `string` (nullable) |
| `input_manifest_url` |  |  | opt | `string` (nullable) |
| `query` |  |  | req | [Query](#model-query) |
|  | `fast` |  | opt | `boolean` (default: False) |
|  | `output_schema` |  | opt | [JsonObject-Input](#model-jsonobject-input) (nullable) |
|  | `text` |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "delegation": {
      "$ref": "#/components/schemas/EndpointDelegation"
    },
    "input_manifest_token": {
      "anyOf": [
        {
          "pattern": "^[0-9a-f]{64}$",
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Input Manifest Token"
    },
    "input_manifest_url": {
      "anyOf": [
        {
          "maxLength": 2000,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Input Manifest Url"
    },
    "query": {
      "$ref": "#/components/schemas/Query"
    }
  },
  "required": [
    "query",
    "delegation"
  ],
  "title": "EndpointExecutionWork",
  "type": "object"
}
```

</details>

<a id="model-endpointfailureacknowledgement"></a>
### Model: EndpointFailureAcknowledgement

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `recorded` |  |  | req | `boolean` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "recorded": {
      "title": "Recorded",
      "type": "boolean"
    }
  },
  "required": [
    "recorded"
  ],
  "title": "EndpointFailureAcknowledgement",
  "type": "object"
}
```

</details>

<a id="model-endpointfailurereport"></a>
### Model: EndpointFailureReport

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `attempted_at` |  |  | req | `string` (format: date-time) |
| `delegation` |  |  | req | [EndpointFailureReportEndpointDelegation](#model-endpointfailurereportendpointdelegation) |
|  | `body_utf8` |  | req | `string` |
|  | `platform_hotkey` |  | req | `string` |
|  | `signature_hex` |  | req | `string` |
| `observed_through` |  |  | req | `string` (format: date-time) |
| `outcome` |  |  | opt | `string` (default: attempted_no_valid_answer) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "attempted_at": {
      "format": "date-time",
      "title": "Attempted At",
      "type": "string"
    },
    "delegation": {
      "$ref": "#/components/schemas/EndpointFailureReportEndpointDelegation"
    },
    "observed_through": {
      "format": "date-time",
      "title": "Observed Through",
      "type": "string"
    },
    "outcome": {
      "const": "attempted_no_valid_answer",
      "default": "attempted_no_valid_answer",
      "title": "Outcome",
      "type": "string"
    }
  },
  "required": [
    "delegation",
    "attempted_at",
    "observed_through"
  ],
  "title": "EndpointFailureReport",
  "type": "object"
}
```

</details>

<a id="model-endpointfailurereportendpointdelegation"></a>
### Model: EndpointFailureReportEndpointDelegation

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `body_utf8` |  |  | req | `string` |
| `platform_hotkey` |  |  | req | `string` |
| `signature_hex` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "description": "Original Platform-signed assignment authority, retained across validator retries.",
  "properties": {
    "body_utf8": {
      "maxLength": 12000,
      "minLength": 1,
      "title": "Body Utf8",
      "type": "string"
    },
    "platform_hotkey": {
      "minLength": 1,
      "title": "Platform Hotkey",
      "type": "string"
    },
    "signature_hex": {
      "maxLength": 128,
      "minLength": 128,
      "pattern": "^[0-9a-f]+$",
      "title": "Signature Hex",
      "type": "string"
    }
  },
  "required": [
    "platform_hotkey",
    "body_utf8",
    "signature_hex"
  ],
  "title": "EndpointDelegation",
  "type": "object"
}
```

</details>

<a id="model-endpointinputmanifest"></a>
### Model: EndpointInputManifest

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `files` |  |  | req | array[[CompetitionInputDownload](#model-competitioninputdownload)] |
|  | `download_url` |  | req | `string` |
|  | `filename` |  | req | `string` |
|  | `sha256` |  | req | `string` |
|  | `size_bytes` |  | req | `integer` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "files": {
      "items": {
        "$ref": "#/components/schemas/CompetitionInputDownload"
      },
      "title": "Files",
      "type": "array"
    }
  },
  "required": [
    "files"
  ],
  "title": "EndpointInputManifest",
  "type": "object"
}
```

</details>

<a id="model-endpointreceipt"></a>
### Model: EndpointReceipt

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `assignment_id` |  |  | req | `string` (format: uuid) |
| `issued_at` |  |  | req | `string` (format: date-time) |
| `receipt_id` |  |  | req | `string` |
| `results` |  |  | req | array[[SearchToolResult](#model-searchtoolresult)] |
|  | `index` |  | req | `integer` |
|  | `note` |  | opt | `string` (nullable) |
|  | `raw` |  | opt | [JsonValue-Output](#model-jsonvalue-output) (nullable) |
|  | `result_id` |  | req | `string` |
|  | `title` |  | opt | `string` (nullable) |
|  | `url` |  | opt | `string` (default: ) |
| `tool` |  |  | req | `string` (enum: [search_web, search_ai, fetch_page, embed_text, rerank, decision_query, llm_chat, test_tool, tooling_info]) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "assignment_id": {
      "format": "uuid",
      "title": "Assignment Id",
      "type": "string"
    },
    "issued_at": {
      "format": "date-time",
      "title": "Issued At",
      "type": "string"
    },
    "receipt_id": {
      "title": "Receipt Id",
      "type": "string"
    },
    "results": {
      "items": {
        "$ref": "#/components/schemas/SearchToolResult"
      },
      "title": "Results",
      "type": "array"
    },
    "tool": {
      "enum": [
        "search_web",
        "search_ai",
        "fetch_page",
        "embed_text",
        "rerank",
        "decision_query",
        "llm_chat",
        "test_tool",
        "tooling_info"
      ],
      "title": "Tool",
      "type": "string"
    }
  },
  "required": [
    "receipt_id",
    "assignment_id",
    "tool",
    "issued_at",
    "results"
  ],
  "title": "EndpointReceipt",
  "type": "object"
}
```

</details>

<a id="model-endpointresponsereport"></a>
### Model: EndpointResponseReport

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `callback_base64` |  |  | req | `string` |
| `delegation` |  |  | req | [EndpointResponseReportEndpointDelegation](#model-endpointresponsereportendpointdelegation) |
|  | `body_utf8` |  | req | `string` |
|  | `platform_hotkey` |  | req | `string` |
|  | `signature_hex` |  | req | `string` |
| `received_at` |  |  | req | `string` (format: date-time) |
| `signature_hex` |  |  | req | `string` |
| `signed_callback_path` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "callback_base64": {
      "maxLength": 1333336,
      "title": "Callback Base64",
      "type": "string"
    },
    "delegation": {
      "$ref": "#/components/schemas/EndpointResponseReportEndpointDelegation"
    },
    "received_at": {
      "format": "date-time",
      "title": "Received At",
      "type": "string"
    },
    "signature_hex": {
      "pattern": "^[0-9a-f]{128}$",
      "title": "Signature Hex",
      "type": "string"
    },
    "signed_callback_path": {
      "maxLength": 2000,
      "minLength": 1,
      "pattern": "^/",
      "title": "Signed Callback Path",
      "type": "string"
    }
  },
  "required": [
    "delegation",
    "received_at",
    "callback_base64",
    "signature_hex",
    "signed_callback_path"
  ],
  "title": "EndpointResponseReport",
  "type": "object"
}
```

</details>

<a id="model-endpointresponsereportendpointdelegation"></a>
### Model: EndpointResponseReportEndpointDelegation

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `body_utf8` |  |  | req | `string` |
| `platform_hotkey` |  |  | req | `string` |
| `signature_hex` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "description": "Original Platform-signed assignment authority, retained across validator retries.",
  "properties": {
    "body_utf8": {
      "maxLength": 12000,
      "minLength": 1,
      "title": "Body Utf8",
      "type": "string"
    },
    "platform_hotkey": {
      "minLength": 1,
      "title": "Platform Hotkey",
      "type": "string"
    },
    "signature_hex": {
      "maxLength": 128,
      "minLength": 128,
      "pattern": "^[0-9a-f]+$",
      "title": "Signature Hex",
      "type": "string"
    }
  },
  "required": [
    "platform_hotkey",
    "body_utf8",
    "signature_hex"
  ],
  "title": "EndpointDelegation",
  "type": "object"
}
```

</details>

<a id="model-endpointsearchrequest"></a>
### Model: EndpointSearchRequest

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `args` |  |  | opt | array[[EndpointSearchRequestJsonValue](#model-endpointsearchrequestjsonvalue)] |
| `kwargs` |  |  | opt | [EndpointSearchRequestJsonObject](#model-endpointsearchrequestjsonobject) |
| `provider` |  |  | req | `string` |
| `receipt_id` |  |  | req | `string` |
| `tool` |  |  | req | [EndpointSearchRequestEndpointSearchTool](#model-endpointsearchrequestendpointsearchtool) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "args": {
      "items": {
        "$ref": "#/components/schemas/EndpointSearchRequestJsonValue"
      },
      "maxItems": 32,
      "title": "Args",
      "type": "array"
    },
    "kwargs": {
      "$ref": "#/components/schemas/EndpointSearchRequestJsonObject"
    },
    "provider": {
      "maxLength": 64,
      "minLength": 1,
      "title": "Provider",
      "type": "string"
    },
    "receipt_id": {
      "maxLength": 256,
      "minLength": 1,
      "pattern": "^[^\\x00]+$",
      "title": "Receipt Id",
      "type": "string"
    },
    "tool": {
      "$ref": "#/components/schemas/EndpointSearchRequestEndpointSearchTool"
    }
  },
  "required": [
    "receipt_id",
    "provider",
    "tool"
  ],
  "title": "EndpointSearchRequest",
  "type": "object"
}
```

</details>

<a id="model-endpointsearchrequestendpointsearchtool"></a>
### Model: EndpointSearchRequestEndpointSearchTool

(no documented fields)

<details>
<summary>JSON schema</summary>

```json
{
  "enum": [
    "search_web",
    "fetch_page"
  ],
  "title": "EndpointSearchTool",
  "type": "string"
}
```

</details>

<a id="model-endpointsearchrequestjsonobject"></a>
### Model: EndpointSearchRequestJsonObject

(no documented fields)

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": {
    "$ref": "#/components/schemas/EndpointSearchRequestJsonValue"
  },
  "type": "object"
}
```

</details>

<a id="model-endpointsearchrequestjsonvalue"></a>
### Model: EndpointSearchRequestJsonValue

(no documented fields)

<details>
<summary>JSON schema</summary>

```json
{
  "anyOf": [
    {
      "type": "string"
    },
    {
      "type": "integer"
    },
    {
      "type": "number"
    },
    {
      "type": "boolean"
    },
    {
      "items": {
        "$ref": "#/components/schemas/EndpointSearchRequestJsonValue"
      },
      "type": "array"
    },
    {
      "additionalProperties": {
        "$ref": "#/components/schemas/EndpointSearchRequestJsonValue"
      },
      "type": "object"
    },
    {
      "type": "null"
    }
  ]
}
```

</details>

<a id="model-endpointsearchresponse"></a>
### Model: EndpointSearchResponse

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `receipt_id` |  |  | req | `string` |
| `response` |  |  | req | [JsonObject-Input](#model-jsonobject-input) |
| `results` |  |  | req | array[[EndpointSearchResult](#model-endpointsearchresult)] |
|  | `note` |  | opt | `string` (nullable) |
|  | `result_id` |  | req | `string` |
|  | `title` |  | opt | `string` (nullable) |
|  | `url` |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "receipt_id": {
      "maxLength": 256,
      "minLength": 1,
      "title": "Receipt Id",
      "type": "string"
    },
    "response": {
      "$ref": "#/components/schemas/JsonObject-Input"
    },
    "results": {
      "items": {
        "$ref": "#/components/schemas/EndpointSearchResult"
      },
      "title": "Results",
      "type": "array"
    }
  },
  "required": [
    "receipt_id",
    "response",
    "results"
  ],
  "title": "EndpointSearchResponse",
  "type": "object"
}
```

</details>

<a id="model-endpointsearchresult"></a>
### Model: EndpointSearchResult

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `note` |  |  | opt | `string` (nullable) |
| `result_id` |  |  | req | `string` |
| `title` |  |  | opt | `string` (nullable) |
| `url` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "note": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Note"
    },
    "result_id": {
      "minLength": 1,
      "title": "Result Id",
      "type": "string"
    },
    "title": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Title"
    },
    "url": {
      "minLength": 1,
      "title": "Url",
      "type": "string"
    }
  },
  "required": [
    "result_id",
    "url"
  ],
  "title": "EndpointSearchResult",
  "type": "object"
}
```

</details>

<a id="model-endpointstartreport"></a>
### Model: EndpointStartReport

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `delegation` |  |  | req | [EndpointStartReportEndpointDelegation](#model-endpointstartreportendpointdelegation) |
|  | `body_utf8` |  | req | `string` |
|  | `platform_hotkey` |  | req | `string` |
|  | `signature_hex` |  | req | `string` |
| `proposed_start` |  |  | req | `string` (format: date-time) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "delegation": {
      "$ref": "#/components/schemas/EndpointStartReportEndpointDelegation"
    },
    "proposed_start": {
      "format": "date-time",
      "title": "Proposed Start",
      "type": "string"
    }
  },
  "required": [
    "delegation",
    "proposed_start"
  ],
  "title": "EndpointStartReport",
  "type": "object"
}
```

</details>

<a id="model-endpointstartreportendpointdelegation"></a>
### Model: EndpointStartReportEndpointDelegation

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `body_utf8` |  |  | req | `string` |
| `platform_hotkey` |  |  | req | `string` |
| `signature_hex` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "description": "Original Platform-signed assignment authority, retained across validator retries.",
  "properties": {
    "body_utf8": {
      "maxLength": 12000,
      "minLength": 1,
      "title": "Body Utf8",
      "type": "string"
    },
    "platform_hotkey": {
      "minLength": 1,
      "title": "Platform Hotkey",
      "type": "string"
    },
    "signature_hex": {
      "maxLength": 128,
      "minLength": 128,
      "pattern": "^[0-9a-f]+$",
      "title": "Signature Hex",
      "type": "string"
    }
  },
  "required": [
    "platform_hotkey",
    "body_utf8",
    "signature_hex"
  ],
  "title": "EndpointDelegation",
  "type": "object"
}
```

</details>

<a id="model-errorbillingdto"></a>
### Model: ErrorBillingDTO

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `actual_cost_provider` |  |  | req | `string` (enum: [openrouter, ai_gateway, deepseek, cloudflare, octen, epochal]) |
| `actual_cost_usd` |  |  | req | `number` |
| `usage` |  |  | opt | [DecisionUsage](#model-decisionusage) (nullable) |
|  | `input_tokens` |  | opt | `integer` (nullable) |
|  | `output_tokens` |  | opt | `integer` (nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "actual_cost_provider": {
      "enum": [
        "openrouter",
        "ai_gateway",
        "deepseek",
        "cloudflare",
        "octen",
        "epochal"
      ],
      "title": "Actual Cost Provider",
      "type": "string"
    },
    "actual_cost_usd": {
      "minimum": 0.0,
      "title": "Actual Cost Usd",
      "type": "number"
    },
    "usage": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/DecisionUsage"
        },
        {
          "type": "null"
        }
      ]
    }
  },
  "required": [
    "actual_cost_usd",
    "actual_cost_provider"
  ],
  "title": "ErrorBillingDTO",
  "type": "object"
}
```

</details>

<a id="model-errorresponse"></a>
### Model: ErrorResponse

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `billing` |  |  | opt | [ErrorBillingDTO](#model-errorbillingdto) (nullable) |
|  | `actual_cost_provider` |  | req | `string` (enum: [openrouter, ai_gateway, deepseek, cloudflare, octen, epochal]) |
|  | `actual_cost_usd` |  | req | `number` |
|  | `usage` |  | opt | [DecisionUsage](#model-decisionusage) (nullable) |
|  |  | `input_tokens` | opt | `integer` (nullable) |
|  |  | `output_tokens` | opt | `integer` (nullable) |
| `error_code` |  |  | req | `string` |
| `message` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "billing": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/ErrorBillingDTO"
        },
        {
          "type": "null"
        }
      ]
    },
    "error_code": {
      "title": "Error Code",
      "type": "string"
    },
    "message": {
      "title": "Message",
      "type": "string"
    }
  },
  "required": [
    "error_code",
    "message"
  ],
  "title": "ErrorResponse",
  "type": "object"
}
```

</details>

<a id="model-evaluationdetails"></a>
### Model: EvaluationDetails

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `elapsed_ms` |  |  | opt | `number` (nullable) |
| `error` |  |  | opt | [EvaluationError](#model-evaluationerror) (nullable) |
|  | `code` |  | req | [MinerTaskErrorCode](#model-minertaskerrorcode) |
|  | `message` |  | req | `string` |
| `score_breakdown` |  |  | opt | [ScoreBreakdown](#model-scorebreakdown) (nullable) |
|  | `comparison_score` |  | req | `number` |
|  | `f1_score` |  | opt | `number` (nullable) |
|  | `f1_score_evidence` |  | opt | [FastScoreEvidence](#model-fastscoreevidence) (nullable) |
|  |  | `excessive_components` | req | array[[FastScoreExcessiveComponent](#model-fastscoreexcessivecomponent)] |
|  |  | `expected_components` | req | array[[FastScoreExpectedComponent](#model-fastscoreexpectedcomponent)] |
|  |  | `precision` | req | `number` |
|  |  | `recall` | req | `number` |
|  | `fast_score_evidence` |  | opt | [FastScoreEvidence](#model-fastscoreevidence) (nullable) |
|  |  | `excessive_components` | req | array[[FastScoreExcessiveComponent](#model-fastscoreexcessivecomponent)] |
|  |  | `expected_components` | req | array[[FastScoreExpectedComponent](#model-fastscoreexpectedcomponent)] |
|  |  | `precision` | req | `number` |
|  |  | `recall` | req | `number` |
|  | `reasoning` |  | opt | [ScorerReasoning](#model-scorerreasoning) (nullable) |
|  |  | `reasoning_tokens` | opt | `integer` (nullable) |
|  |  | `text` | opt | `string` (nullable) |
|  | `scoring_version` |  | req | `string` |
|  | `total_score` |  | req | `number` |
| `scoring_judge_usage` |  |  | opt | [JudgeUsageSummary](#model-judgeusagesummary) (nullable) |
|  | `actual_cost_usd` |  | req | `number` (nullable) |
|  | `call_count` |  | req | `integer` |
|  | `completion_tokens` |  | req | `integer` |
|  | `models` |  | req | array[[JudgeModelUsage](#model-judgemodelusage)] |
|  |  | `actual_cost_evidence` | opt | `string` (nullable) |
|  |  | `actual_cost_provider` | opt | `string` (nullable) |
|  |  | `actual_cost_source` | req | `string` (enum: [provider_actual, unavailable]) |
|  |  | `actual_cost_usd` | req | `number` (nullable) |
|  |  | `call_count` | req | `integer` |
|  |  | `completion_tokens` | req | `integer` |
|  |  | `model` | req | `string` |
|  |  | `prompt_tokens` | req | `integer` |
|  |  | `provider` | req | `string` |
|  |  | `reasoning_tokens` | req | `integer` (nullable) |
|  |  | `total_tokens` | req | `integer` |
|  | `prompt_tokens` |  | req | `integer` |
|  | `reasoning_tokens` |  | req | `integer` |
|  | `total_tokens` |  | req | `integer` |
| `total_tool_usage` |  |  | opt | [ToolUsageSummary](#model-toolusagesummary) |
|  | `actual_cost_by_provider` |  | opt | `object` |
|  | `actual_total_cost_usd` |  | opt | `number` (nullable) |
|  | `decision_reference_cost_by_provider` |  | opt | `object` |
|  | `embedding` |  | opt | [EmbeddingToolUsageSummary](#model-embeddingtoolusagesummary) |
|  |  | `actual_cost` | opt | `number` (nullable) |
|  |  | `call_count` | opt | `integer` (default: 0) |
|  |  | `cost` | opt | `number` (default: 0.0) |
|  |  | `reference_cost` | opt | `number` (default: 0.0) |
|  | `embedding_cost` |  | opt | `number` (default: 0.0) |
|  | `llm` |  | opt | [LlmUsageSummary](#model-llmusagesummary) |
|  |  | `actual_cost` | opt | `number` (nullable) |
|  |  | `call_count` | opt | `integer` (default: 0) |
|  |  | `completion_tokens` | opt | `integer` (default: 0) |
|  |  | `cost` | opt | `number` (default: 0.0) |
|  |  | `prompt_tokens` | opt | `integer` (default: 0) |
|  |  | `providers` | opt | `object` |
|  |  | `reasoning_tokens` | opt | `integer` (default: 0) |
|  |  | `reference_cost` | opt | `number` (default: 0.0) |
|  |  | `total_tokens` | opt | `integer` (default: 0) |
|  | `llm_cost` |  | opt | `number` (default: 0.0) |
|  | `reference_cost_by_provider` |  | opt | `object` |
|  | `reference_total_cost_usd` |  | opt | `number` (default: 0.0) |
|  | `rerank_reference_cost_by_provider` |  | opt | `object` |
|  | `search_tool` |  | opt | [SearchToolUsageSummary](#model-searchtoolusagesummary) |
|  |  | `actual_cost` | opt | `number` (nullable) |
|  |  | `call_count` | opt | `integer` (default: 0) |
|  |  | `cost` | opt | `number` (default: 0.0) |
|  |  | `reference_cost` | opt | `number` (default: 0.0) |
|  | `search_tool_cost` |  | opt | `number` (default: 0.0) |
| `trace` |  |  | opt | [EvaluationTrace](#model-evaluationtrace) (nullable) |
|  | `entrypoint_invocation_ms` |  | opt | `number` (nullable) |
|  | `orchestration_ms` |  | opt | `number` (nullable) |
|  | `scoring_judge_attempt_count` |  | opt | `integer` (nullable) |
|  | `scoring_judge_duration_ms` |  | opt | `number` (nullable) |
|  | `scoring_judge_retry_count` |  | opt | `integer` (nullable) |
|  | `scoring_judge_retry_reasons` |  | opt | array[`string`] (default: []) |
|  | `scoring_judge_selected_routes` |  | opt | array[`string`] (default: []) |
|  | `scoring_judge_status` |  | opt | `string` (enum: [ok, exhausted, failed]; nullable) |
|  | `scoring_ms` |  | opt | `number` (nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "elapsed_ms": {
      "anyOf": [
        {
          "minimum": 0.0,
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Elapsed Ms"
    },
    "error": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/EvaluationError"
        },
        {
          "type": "null"
        }
      ]
    },
    "score_breakdown": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/ScoreBreakdown"
        },
        {
          "type": "null"
        }
      ]
    },
    "scoring_judge_usage": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/JudgeUsageSummary"
        },
        {
          "type": "null"
        }
      ]
    },
    "total_tool_usage": {
      "$ref": "#/components/schemas/ToolUsageSummary"
    },
    "trace": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/EvaluationTrace"
        },
        {
          "type": "null"
        }
      ]
    }
  },
  "title": "EvaluationDetails",
  "type": "object"
}
```

</details>

<a id="model-evaluationerror"></a>
### Model: EvaluationError

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `code` |  |  | req | [MinerTaskErrorCode](#model-minertaskerrorcode) |
| `message` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "code": {
      "$ref": "#/components/schemas/MinerTaskErrorCode"
    },
    "message": {
      "minLength": 1,
      "title": "Message",
      "type": "string"
    }
  },
  "required": [
    "code",
    "message"
  ],
  "title": "EvaluationError",
  "type": "object"
}
```

</details>

<a id="model-evaluationtrace"></a>
### Model: EvaluationTrace

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `entrypoint_invocation_ms` |  |  | opt | `number` (nullable) |
| `orchestration_ms` |  |  | opt | `number` (nullable) |
| `scoring_judge_attempt_count` |  |  | opt | `integer` (nullable) |
| `scoring_judge_duration_ms` |  |  | opt | `number` (nullable) |
| `scoring_judge_retry_count` |  |  | opt | `integer` (nullable) |
| `scoring_judge_retry_reasons` |  |  | opt | array[`string`] (default: []) |
| `scoring_judge_selected_routes` |  |  | opt | array[`string`] (default: []) |
| `scoring_judge_status` |  |  | opt | `string` (enum: [ok, exhausted, failed]; nullable) |
| `scoring_ms` |  |  | opt | `number` (nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "entrypoint_invocation_ms": {
      "anyOf": [
        {
          "minimum": 0.0,
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Entrypoint Invocation Ms"
    },
    "orchestration_ms": {
      "anyOf": [
        {
          "minimum": 0.0,
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Orchestration Ms"
    },
    "scoring_judge_attempt_count": {
      "anyOf": [
        {
          "minimum": 0.0,
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "title": "Scoring Judge Attempt Count"
    },
    "scoring_judge_duration_ms": {
      "anyOf": [
        {
          "minimum": 0.0,
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Scoring Judge Duration Ms"
    },
    "scoring_judge_retry_count": {
      "anyOf": [
        {
          "minimum": 0.0,
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "title": "Scoring Judge Retry Count"
    },
    "scoring_judge_retry_reasons": {
      "default": [],
      "items": {
        "type": "string"
      },
      "title": "Scoring Judge Retry Reasons",
      "type": "array"
    },
    "scoring_judge_selected_routes": {
      "default": [],
      "items": {
        "type": "string"
      },
      "title": "Scoring Judge Selected Routes",
      "type": "array"
    },
    "scoring_judge_status": {
      "anyOf": [
        {
          "enum": [
            "ok",
            "exhausted",
            "failed"
          ],
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Scoring Judge Status"
    },
    "scoring_ms": {
      "anyOf": [
        {
          "minimum": 0.0,
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Scoring Ms"
    }
  },
  "title": "EvaluationTrace",
  "type": "object"
}
```

</details>

<a id="model-externalevalresultmodel"></a>
### Model: ExternalEvalResultModel

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `criteria` |  |  | req | array[[CriterionAssessmentModel](#model-criterionassessmentmodel)] |
|  | `aggregate_score` |  | req | `number` |
|  | `criterion_evaluations` |  | req | array[[CriterionEvaluationModel](#model-criterionevaluationmodel) (nullable)] |
|  |  | `citations` | opt | array[[CitationModel](#model-citationmodel)] (default: []) |
|  |  | `internal_metadata` | opt | `object` (nullable) |
|  |  | `justification` | req | `string` |
|  |  | `spans` | opt | array[[SpanModel](#model-spanmodel)] (default: []) |
|  |  | `verdict` | req | `integer` |
|  | `criterion_id` |  | req | `string` |
|  | `verdict_options` |  | req | array[[VerdictOptionModel](#model-verdictoptionmodel)] |
|  |  | `description` | req | `string` |
|  |  | `value` | req | `integer` |
| `overall_rationale` |  |  | opt | `string` (nullable) |
| `rubric_id` |  |  | req | `string` |
| `rubric_score` |  |  | req | `number` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "criteria": {
      "items": {
        "$ref": "#/components/schemas/CriterionAssessmentModel"
      },
      "title": "Criteria",
      "type": "array"
    },
    "overall_rationale": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Overall Rationale"
    },
    "rubric_id": {
      "title": "Rubric Id",
      "type": "string"
    },
    "rubric_score": {
      "title": "Rubric Score",
      "type": "number"
    }
  },
  "required": [
    "rubric_id",
    "criteria",
    "rubric_score"
  ],
  "title": "ExternalEvalResultModel",
  "type": "object"
}
```

</details>

<a id="model-failuredetailpayload"></a>
### Model: FailureDetailPayload

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `artifact_id` |  |  | opt | `string` (format: uuid; nullable) |
| `error_code` |  |  | req | `string` |
| `error_message` |  |  | req | `string` |
| `exception_type` |  |  | opt | `string` (nullable) |
| `occurred_at` |  |  | req | `string` (format: date-time) |
| `sandbox_diagnostics` |  |  | opt | [SandboxFailureDiagnostics](#model-sandboxfailurediagnostics) (nullable) |
|  | `container_id` |  | opt | `string` (nullable) |
|  | `container_name` |  | opt | `string` (nullable) |
|  | `docker_inspect_error_tail` |  | opt | `string` (nullable) |
|  | `docker_logs_error_tail` |  | opt | `string` (nullable) |
|  | `docker_logs_tail` |  | opt | `string` (nullable) |
|  | `error_text` |  | opt | `string` (nullable) |
|  | `exit_code` |  | opt | `integer` (nullable) |
|  | `image` |  | opt | `string` (nullable) |
|  | `oom_killed` |  | opt | `boolean` (nullable) |
|  | `pull_policy` |  | opt | `string` (nullable) |
|  | `pull_returncode` |  | opt | `integer` (nullable) |
|  | `pull_stderr_tail` |  | opt | `string` (nullable) |
|  | `pull_stdout_tail` |  | opt | `string` (nullable) |
|  | `run_returncode` |  | opt | `integer` (nullable) |
|  | `run_stderr_tail` |  | opt | `string` (nullable) |
|  | `run_stdout_tail` |  | opt | `string` (nullable) |
|  | `state_error` |  | opt | `string` (nullable) |
|  | `status` |  | opt | `string` (nullable) |
| `task_id` |  |  | opt | `string` (format: uuid; nullable) |
| `traceback` |  |  | opt | `string` (nullable) |
| `uid` |  |  | opt | `integer` (nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "artifact_id": {
      "anyOf": [
        {
          "format": "uuid",
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Artifact Id"
    },
    "error_code": {
      "title": "Error Code",
      "type": "string"
    },
    "error_message": {
      "title": "Error Message",
      "type": "string"
    },
    "exception_type": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Exception Type"
    },
    "occurred_at": {
      "format": "date-time",
      "title": "Occurred At",
      "type": "string"
    },
    "sandbox_diagnostics": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/SandboxFailureDiagnostics"
        },
        {
          "type": "null"
        }
      ]
    },
    "task_id": {
      "anyOf": [
        {
          "format": "uuid",
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Task Id"
    },
    "traceback": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Traceback"
    },
    "uid": {
      "anyOf": [
        {
          "minimum": 0.0,
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "title": "Uid"
    }
  },
  "required": [
    "error_code",
    "error_message",
    "occurred_at"
  ],
  "title": "FailureDetailPayload",
  "type": "object"
}
```

</details>

<a id="model-fastscoreevidence"></a>
### Model: FastScoreEvidence

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `excessive_components` |  |  | req | array[[FastScoreExcessiveComponent](#model-fastscoreexcessivecomponent)] |
|  | `component_id` |  | req | `string` |
| `expected_components` |  |  | req | array[[FastScoreExpectedComponent](#model-fastscoreexpectedcomponent)] |
|  | `component_id` |  | req | `string` |
|  | `is_correct` |  | req | `boolean` |
| `precision` |  |  | req | `number` |
| `recall` |  |  | req | `number` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "description": "Persisted component judgment and deterministic metrics for one fast score.",
  "properties": {
    "excessive_components": {
      "items": {
        "$ref": "#/components/schemas/FastScoreExcessiveComponent"
      },
      "title": "Excessive Components",
      "type": "array"
    },
    "expected_components": {
      "items": {
        "$ref": "#/components/schemas/FastScoreExpectedComponent"
      },
      "minItems": 1,
      "title": "Expected Components",
      "type": "array"
    },
    "precision": {
      "maximum": 1.0,
      "minimum": 0.0,
      "title": "Precision",
      "type": "number"
    },
    "recall": {
      "maximum": 1.0,
      "minimum": 0.0,
      "title": "Recall",
      "type": "number"
    }
  },
  "required": [
    "expected_components",
    "excessive_components",
    "precision",
    "recall"
  ],
  "title": "FastScoreEvidence",
  "type": "object"
}
```

</details>

<a id="model-fastscoreexcessivecomponent"></a>
### Model: FastScoreExcessiveComponent

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `component_id` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "description": "One excessive answer component retained as fast-score evidence.",
  "properties": {
    "component_id": {
      "minLength": 1,
      "title": "Component Id",
      "type": "string"
    }
  },
  "required": [
    "component_id"
  ],
  "title": "FastScoreExcessiveComponent",
  "type": "object"
}
```

</details>

<a id="model-fastscoreexpectedcomponent"></a>
### Model: FastScoreExpectedComponent

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `component_id` |  |  | req | `string` |
| `is_correct` |  |  | req | `boolean` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "description": "One required answer component retained as fast-score evidence.",
  "properties": {
    "component_id": {
      "minLength": 1,
      "title": "Component Id",
      "type": "string"
    },
    "is_correct": {
      "title": "Is Correct",
      "type": "boolean"
    }
  },
  "required": [
    "component_id",
    "is_correct"
  ],
  "title": "FastScoreExpectedComponent",
  "type": "object"
}
```

</details>

<a id="model-feedsearchhitmodel"></a>
### Model: FeedSearchHitModel

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `content_id` |  |  | req | `string` (format: uuid) |
| `content_review_rubric_result` |  |  | opt | [ExternalEvalResultModel](#model-externalevalresultmodel) (nullable) |
|  | `criteria` |  | req | array[[CriterionAssessmentModel](#model-criterionassessmentmodel)] |
|  |  | `aggregate_score` | req | `number` |
|  |  | `criterion_evaluations` | req | array[[CriterionEvaluationModel](#model-criterionevaluationmodel) (nullable)] |
|  |  | `criterion_id` | req | `string` |
|  |  | `verdict_options` | req | array[[VerdictOptionModel](#model-verdictoptionmodel)] |
|  | `overall_rationale` |  | opt | `string` (nullable) |
|  | `rubric_id` |  | req | `string` |
|  | `rubric_score` |  | req | `number` |
| `content_review_topic_gate` |  |  | opt | [TopicGateModel](#model-topicgatemodel) (nullable) |
|  | `criteria` |  | opt | array[[CriterionAssessmentModel](#model-criterionassessmentmodel)] (default: []) |
|  |  | `aggregate_score` | req | `number` |
|  |  | `criterion_evaluations` | req | array[[CriterionEvaluationModel](#model-criterionevaluationmodel) (nullable)] |
|  |  | `criterion_id` | req | `string` |
|  |  | `verdict_options` | req | array[[VerdictOptionModel](#model-verdictoptionmodel)] |
|  | `score` |  | opt | `number` (nullable) |
| `decision` |  |  | opt | `string` (nullable) |
| `enqueue_seq` |  |  | req | `integer` |
| `external_id` |  |  | req | `string` |
| `is_excluded` |  |  | opt | `boolean` (nullable) |
| `job_error_code` |  |  | opt | `string` (nullable) |
| `job_error_message` |  |  | opt | `string` (nullable) |
| `job_id` |  |  | req | `string` (format: uuid) |
| `job_status` |  |  | opt | `string` (nullable) |
| `provider` |  |  | req | `string` |
| `requested_at_epoch_ms` |  |  | req | `integer` |
| `score` |  |  | opt | `number` (nullable) |
| `text` |  |  | req | `string` |
| `url` |  |  | opt | `string` (nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "content_id": {
      "format": "uuid",
      "title": "Content Id",
      "type": "string"
    },
    "content_review_rubric_result": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/ExternalEvalResultModel"
        },
        {
          "type": "null"
        }
      ]
    },
    "content_review_topic_gate": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/TopicGateModel"
        },
        {
          "type": "null"
        }
      ]
    },
    "decision": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Decision"
    },
    "enqueue_seq": {
      "title": "Enqueue Seq",
      "type": "integer"
    },
    "external_id": {
      "title": "External Id",
      "type": "string"
    },
    "is_excluded": {
      "anyOf": [
        {
          "type": "boolean"
        },
        {
          "type": "null"
        }
      ],
      "title": "Is Excluded"
    },
    "job_error_code": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Job Error Code"
    },
    "job_error_message": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Job Error Message"
    },
    "job_id": {
      "format": "uuid",
      "title": "Job Id",
      "type": "string"
    },
    "job_status": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Job Status"
    },
    "provider": {
      "title": "Provider",
      "type": "string"
    },
    "requested_at_epoch_ms": {
      "title": "Requested At Epoch Ms",
      "type": "integer"
    },
    "score": {
      "anyOf": [
        {
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Score"
    },
    "text": {
      "title": "Text",
      "type": "string"
    },
    "url": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Url"
    }
  },
  "required": [
    "job_id",
    "content_id",
    "provider",
    "external_id",
    "text",
    "requested_at_epoch_ms",
    "enqueue_seq"
  ],
  "title": "FeedSearchHitModel",
  "type": "object"
}
```

</details>

<a id="model-feedsearchrequestmodel"></a>
### Model: FeedSearchRequestModel

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `enqueue_seq` |  |  | opt | `integer` (nullable) |
| `feed_id` |  |  | req | `string` (format: uuid) |
| `num_hit` |  |  | opt | `integer` (default: 20) |
| `search_queries` |  |  | req | array[`string`] |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "enqueue_seq": {
      "anyOf": [
        {
          "minimum": 0.0,
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "title": "Enqueue Seq"
    },
    "feed_id": {
      "format": "uuid",
      "title": "Feed Id",
      "type": "string"
    },
    "num_hit": {
      "default": 20,
      "maximum": 200.0,
      "minimum": 1.0,
      "title": "Num Hit",
      "type": "integer"
    },
    "search_queries": {
      "items": {
        "type": "string"
      },
      "minItems": 1,
      "title": "Search Queries",
      "type": "array"
    }
  },
  "required": [
    "feed_id",
    "search_queries"
  ],
  "title": "FeedSearchRequestModel",
  "type": "object"
}
```

</details>

<a id="model-feedsearchresponsemodel"></a>
### Model: FeedSearchResponseModel

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `hits` |  |  | req | array[[FeedSearchHitModel](#model-feedsearchhitmodel)] |
|  | `content_id` |  | req | `string` (format: uuid) |
|  | `content_review_rubric_result` |  | opt | [ExternalEvalResultModel](#model-externalevalresultmodel) (nullable) |
|  |  | `criteria` | req | array[[CriterionAssessmentModel](#model-criterionassessmentmodel)] |
|  |  | `overall_rationale` | opt | `string` (nullable) |
|  |  | `rubric_id` | req | `string` |
|  |  | `rubric_score` | req | `number` |
|  | `content_review_topic_gate` |  | opt | [TopicGateModel](#model-topicgatemodel) (nullable) |
|  |  | `criteria` | opt | array[[CriterionAssessmentModel](#model-criterionassessmentmodel)] (default: []) |
|  |  | `score` | opt | `number` (nullable) |
|  | `decision` |  | opt | `string` (nullable) |
|  | `enqueue_seq` |  | req | `integer` |
|  | `external_id` |  | req | `string` |
|  | `is_excluded` |  | opt | `boolean` (nullable) |
|  | `job_error_code` |  | opt | `string` (nullable) |
|  | `job_error_message` |  | opt | `string` (nullable) |
|  | `job_id` |  | req | `string` (format: uuid) |
|  | `job_status` |  | opt | `string` (nullable) |
|  | `provider` |  | req | `string` |
|  | `requested_at_epoch_ms` |  | req | `integer` |
|  | `score` |  | opt | `number` (nullable) |
|  | `text` |  | req | `string` |
|  | `url` |  | opt | `string` (nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "hits": {
      "items": {
        "$ref": "#/components/schemas/FeedSearchHitModel"
      },
      "title": "Hits",
      "type": "array"
    }
  },
  "required": [
    "hits"
  ],
  "title": "FeedSearchResponseModel",
  "type": "object"
}
```

</details>

<a id="model-getrepofilerequest"></a>
### Model: GetRepoFileRequest

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `commit_sha` |  |  | req | `string` |
| `end_line` |  |  | opt | `integer` (nullable) |
| `path` |  |  | req | `string` |
| `repo_url` |  |  | req | `string` |
| `start_line` |  |  | opt | `integer` (nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "description": "Query parameters for the platform repo file callback.",
  "properties": {
    "commit_sha": {
      "pattern": "^[0-9a-f]{40}$",
      "title": "Commit Sha",
      "type": "string"
    },
    "end_line": {
      "anyOf": [
        {
          "minimum": 1.0,
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "title": "End Line"
    },
    "path": {
      "title": "Path",
      "type": "string"
    },
    "repo_url": {
      "title": "Repo Url",
      "type": "string"
    },
    "start_line": {
      "anyOf": [
        {
          "minimum": 1.0,
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "title": "Start Line"
    }
  },
  "required": [
    "repo_url",
    "commit_sha",
    "path"
  ],
  "title": "GetRepoFileRequest",
  "type": "object"
}
```

</details>

<a id="model-getrepofileresponse"></a>
### Model: GetRepoFileResponse

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `data` |  |  | opt | array[[GetRepoFileResult](#model-getrepofileresult)] |
|  | `excerpt` |  | opt | `string` (nullable) |
|  | `path` |  | req | `string` |
|  | `text` |  | req | `string` |
|  | `title` |  | opt | `string` (nullable) |
|  | `url` |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "description": "Response payload for the platform repo file callback.",
  "properties": {
    "data": {
      "items": {
        "$ref": "#/components/schemas/GetRepoFileResult"
      },
      "title": "Data",
      "type": "array"
    }
  },
  "title": "GetRepoFileResponse",
  "type": "object"
}
```

</details>

<a id="model-getrepofileresult"></a>
### Model: GetRepoFileResult

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `excerpt` |  |  | opt | `string` (nullable) |
| `path` |  |  | req | `string` |
| `text` |  |  | req | `string` |
| `title` |  |  | opt | `string` (nullable) |
| `url` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "description": "Single repository file response item.",
  "properties": {
    "excerpt": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Excerpt"
    },
    "path": {
      "title": "Path",
      "type": "string"
    },
    "text": {
      "title": "Text",
      "type": "string"
    },
    "title": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Title"
    },
    "url": {
      "title": "Url",
      "type": "string"
    }
  },
  "required": [
    "path",
    "url",
    "text"
  ],
  "title": "GetRepoFileResult",
  "type": "object"
}
```

</details>

<a id="model-httpvalidationerror"></a>
### Model: HTTPValidationError

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `detail` |  |  | opt | array[[ValidationError](#model-validationerror)] |
|  | `ctx` |  | opt | `object` |
|  | `input` |  | opt | `object` |
|  | `loc` |  | req | array[anyOf: `string` OR `integer`] |
|  | `msg` |  | req | `string` |
|  | `type` |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "detail": {
      "items": {
        "$ref": "#/components/schemas/ValidationError"
      },
      "title": "Detail",
      "type": "array"
    }
  },
  "title": "HTTPValidationError",
  "type": "object"
}
```

</details>

<a id="model-jsonobject-input"></a>
### Model: JsonObject-Input

(no documented fields)

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": {
    "$ref": "#/components/schemas/JsonValue-Input"
  },
  "type": "object"
}
```

</details>

<a id="model-jsonobject-output"></a>
### Model: JsonObject-Output

(no documented fields)

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": {
    "$ref": "#/components/schemas/JsonValue-Output"
  },
  "type": "object"
}
```

</details>

<a id="model-jsonvalue-input"></a>
### Model: JsonValue-Input

(no documented fields)

<details>
<summary>JSON schema</summary>

```json
{
  "anyOf": [
    {
      "type": "string"
    },
    {
      "type": "integer"
    },
    {
      "type": "number"
    },
    {
      "type": "boolean"
    },
    {
      "items": {
        "$ref": "#/components/schemas/JsonValue-Input"
      },
      "type": "array"
    },
    {
      "additionalProperties": {
        "$ref": "#/components/schemas/JsonValue-Input"
      },
      "type": "object"
    },
    {
      "type": "null"
    }
  ]
}
```

</details>

<a id="model-jsonvalue-output"></a>
### Model: JsonValue-Output

(no documented fields)

<details>
<summary>JSON schema</summary>

```json
{
  "anyOf": [
    {
      "type": "string"
    },
    {
      "type": "integer"
    },
    {
      "type": "number"
    },
    {
      "type": "boolean"
    },
    {
      "items": {
        "$ref": "#/components/schemas/JsonValue-Output"
      },
      "type": "array"
    },
    {
      "additionalProperties": {
        "$ref": "#/components/schemas/JsonValue-Output"
      },
      "type": "object"
    },
    {
      "type": "null"
    }
  ]
}
```

</details>

<a id="model-judgemodelusage"></a>
### Model: JudgeModelUsage

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `actual_cost_evidence` |  |  | opt | `string` (nullable) |
| `actual_cost_provider` |  |  | opt | `string` (nullable) |
| `actual_cost_source` |  |  | req | `string` (enum: [provider_actual, unavailable]) |
| `actual_cost_usd` |  |  | req | `number` (nullable) |
| `call_count` |  |  | req | `integer` |
| `completion_tokens` |  |  | req | `integer` |
| `model` |  |  | req | `string` |
| `prompt_tokens` |  |  | req | `integer` |
| `provider` |  |  | req | `string` |
| `reasoning_tokens` |  |  | req | `integer` (nullable) |
| `total_tokens` |  |  | req | `integer` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "actual_cost_evidence": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Actual Cost Evidence"
    },
    "actual_cost_provider": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Actual Cost Provider"
    },
    "actual_cost_source": {
      "enum": [
        "provider_actual",
        "unavailable"
      ],
      "title": "Actual Cost Source",
      "type": "string"
    },
    "actual_cost_usd": {
      "anyOf": [
        {
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Actual Cost Usd"
    },
    "call_count": {
      "title": "Call Count",
      "type": "integer"
    },
    "completion_tokens": {
      "title": "Completion Tokens",
      "type": "integer"
    },
    "model": {
      "title": "Model",
      "type": "string"
    },
    "prompt_tokens": {
      "title": "Prompt Tokens",
      "type": "integer"
    },
    "provider": {
      "title": "Provider",
      "type": "string"
    },
    "reasoning_tokens": {
      "anyOf": [
        {
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "title": "Reasoning Tokens"
    },
    "total_tokens": {
      "title": "Total Tokens",
      "type": "integer"
    }
  },
  "required": [
    "provider",
    "model",
    "call_count",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "reasoning_tokens",
    "actual_cost_usd",
    "actual_cost_source"
  ],
  "title": "JudgeModelUsage",
  "type": "object"
}
```

</details>

<a id="model-judgeusagesummary"></a>
### Model: JudgeUsageSummary

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `actual_cost_usd` |  |  | req | `number` (nullable) |
| `call_count` |  |  | req | `integer` |
| `completion_tokens` |  |  | req | `integer` |
| `models` |  |  | req | array[[JudgeModelUsage](#model-judgemodelusage)] |
|  | `actual_cost_evidence` |  | opt | `string` (nullable) |
|  | `actual_cost_provider` |  | opt | `string` (nullable) |
|  | `actual_cost_source` |  | req | `string` (enum: [provider_actual, unavailable]) |
|  | `actual_cost_usd` |  | req | `number` (nullable) |
|  | `call_count` |  | req | `integer` |
|  | `completion_tokens` |  | req | `integer` |
|  | `model` |  | req | `string` |
|  | `prompt_tokens` |  | req | `integer` |
|  | `provider` |  | req | `string` |
|  | `reasoning_tokens` |  | req | `integer` (nullable) |
|  | `total_tokens` |  | req | `integer` |
| `prompt_tokens` |  |  | req | `integer` |
| `reasoning_tokens` |  |  | req | `integer` |
| `total_tokens` |  |  | req | `integer` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "actual_cost_usd": {
      "anyOf": [
        {
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Actual Cost Usd"
    },
    "call_count": {
      "title": "Call Count",
      "type": "integer"
    },
    "completion_tokens": {
      "title": "Completion Tokens",
      "type": "integer"
    },
    "models": {
      "items": {
        "$ref": "#/components/schemas/JudgeModelUsage"
      },
      "title": "Models",
      "type": "array"
    },
    "prompt_tokens": {
      "title": "Prompt Tokens",
      "type": "integer"
    },
    "reasoning_tokens": {
      "title": "Reasoning Tokens",
      "type": "integer"
    },
    "total_tokens": {
      "title": "Total Tokens",
      "type": "integer"
    }
  },
  "required": [
    "call_count",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "reasoning_tokens",
    "actual_cost_usd",
    "models"
  ],
  "title": "JudgeUsageSummary",
  "type": "object"
}
```

</details>

<a id="model-llmmodelusagecost"></a>
### Model: LlmModelUsageCost

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `actual_cost` |  |  | opt | `number` (nullable) |
| `cost` |  |  | opt | `number` (default: 0.0) |
| `reference_cost` |  |  | opt | `number` (default: 0.0) |
| `usage` |  |  | opt | [LlmUsageTotals](#model-llmusagetotals) |
|  | `call_count` |  | opt | `integer` (default: 0) |
|  | `completion_tokens` |  | opt | `integer` (default: 0) |
|  | `prompt_tokens` |  | opt | `integer` (default: 0) |
|  | `reasoning_tokens` |  | opt | `integer` (default: 0) |
|  | `total_tokens` |  | opt | `integer` (default: 0) |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "actual_cost": {
      "anyOf": [
        {
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Actual Cost"
    },
    "cost": {
      "default": 0.0,
      "title": "Cost",
      "type": "number"
    },
    "reference_cost": {
      "default": 0.0,
      "title": "Reference Cost",
      "type": "number"
    },
    "usage": {
      "$ref": "#/components/schemas/LlmUsageTotals"
    }
  },
  "title": "LlmModelUsageCost",
  "type": "object"
}
```

</details>

<a id="model-llmusagesummary"></a>
### Model: LlmUsageSummary

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `actual_cost` |  |  | opt | `number` (nullable) |
| `call_count` |  |  | opt | `integer` (default: 0) |
| `completion_tokens` |  |  | opt | `integer` (default: 0) |
| `cost` |  |  | opt | `number` (default: 0.0) |
| `prompt_tokens` |  |  | opt | `integer` (default: 0) |
| `providers` |  |  | opt | `object` |
| `reasoning_tokens` |  |  | opt | `integer` (default: 0) |
| `reference_cost` |  |  | opt | `number` (default: 0.0) |
| `total_tokens` |  |  | opt | `integer` (default: 0) |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "actual_cost": {
      "anyOf": [
        {
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Actual Cost"
    },
    "call_count": {
      "default": 0,
      "title": "Call Count",
      "type": "integer"
    },
    "completion_tokens": {
      "default": 0,
      "title": "Completion Tokens",
      "type": "integer"
    },
    "cost": {
      "default": 0.0,
      "title": "Cost",
      "type": "number"
    },
    "prompt_tokens": {
      "default": 0,
      "title": "Prompt Tokens",
      "type": "integer"
    },
    "providers": {
      "additionalProperties": {
        "additionalProperties": {
          "$ref": "#/components/schemas/LlmModelUsageCost"
        },
        "type": "object"
      },
      "title": "Providers",
      "type": "object"
    },
    "reasoning_tokens": {
      "default": 0,
      "title": "Reasoning Tokens",
      "type": "integer"
    },
    "reference_cost": {
      "default": 0.0,
      "title": "Reference Cost",
      "type": "number"
    },
    "total_tokens": {
      "default": 0,
      "title": "Total Tokens",
      "type": "integer"
    }
  },
  "title": "LlmUsageSummary",
  "type": "object"
}
```

</details>

<a id="model-llmusagetotals"></a>
### Model: LlmUsageTotals

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `call_count` |  |  | opt | `integer` (default: 0) |
| `completion_tokens` |  |  | opt | `integer` (default: 0) |
| `prompt_tokens` |  |  | opt | `integer` (default: 0) |
| `reasoning_tokens` |  |  | opt | `integer` (default: 0) |
| `total_tokens` |  |  | opt | `integer` (default: 0) |

<details>
<summary>JSON schema</summary>

```json
{
  "description": "Accumulated token usage for a single provider/model pair.",
  "properties": {
    "call_count": {
      "default": 0,
      "title": "Call Count",
      "type": "integer"
    },
    "completion_tokens": {
      "default": 0,
      "title": "Completion Tokens",
      "type": "integer"
    },
    "prompt_tokens": {
      "default": 0,
      "title": "Prompt Tokens",
      "type": "integer"
    },
    "reasoning_tokens": {
      "default": 0,
      "title": "Reasoning Tokens",
      "type": "integer"
    },
    "total_tokens": {
      "default": 0,
      "title": "Total Tokens",
      "type": "integer"
    }
  },
  "title": "LlmUsageTotals",
  "type": "object"
}
```

</details>

<a id="model-localidjoinspec"></a>
### Model: LocalIdJoinSpec

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `context_fields` |  |  | opt | array[`string`] (default: []) |
| `label` |  |  | opt | `string` (nullable) |
| `lookup_collection_path` |  |  | req | `string` |
| `lookup_extract_fields` |  |  | req | array[`string`] |
| `lookup_id_field` |  |  | opt | `string` (nullable) |
| `source_id_path` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "description": "Declarative per-answer foreign-key resolution spec.",
  "properties": {
    "context_fields": {
      "default": [],
      "items": {
        "type": "string"
      },
      "title": "Context Fields",
      "type": "array"
    },
    "label": {
      "anyOf": [
        {
          "minLength": 1,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Label"
    },
    "lookup_collection_path": {
      "minLength": 2,
      "title": "Lookup Collection Path",
      "type": "string"
    },
    "lookup_extract_fields": {
      "items": {
        "type": "string"
      },
      "minItems": 1,
      "title": "Lookup Extract Fields",
      "type": "array"
    },
    "lookup_id_field": {
      "anyOf": [
        {
          "minLength": 1,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Lookup Id Field"
    },
    "source_id_path": {
      "minLength": 2,
      "title": "Source Id Path",
      "type": "string"
    }
  },
  "required": [
    "source_id_path",
    "lookup_collection_path",
    "lookup_extract_fields"
  ],
  "title": "LocalIdJoinSpec",
  "type": "object"
}
```

</details>

<a id="model-minerconfigdeleterequest"></a>
### Model: MinerConfigDeleteRequest

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `key` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "key": {
      "title": "Key",
      "type": "string"
    }
  },
  "required": [
    "key"
  ],
  "title": "MinerConfigDeleteRequest",
  "type": "object"
}
```

</details>

<a id="model-minerconfigputrequest"></a>
### Model: MinerConfigPutRequest

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `key` |  |  | req | `string` |
| `value` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "key": {
      "title": "Key",
      "type": "string"
    },
    "value": {
      "title": "Value",
      "type": "string"
    }
  },
  "required": [
    "key",
    "value"
  ],
  "title": "MinerConfigPutRequest",
  "type": "object"
}
```

</details>

<a id="model-minerconfigresponse"></a>
### Model: MinerConfigResponse

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `miner_hotkey_ss58` |  |  | req | `string` |
| `provider_credentials` |  |  | req | `object` |
| `task_retry_count` |  |  | req | `integer` |
| `uid` |  |  | req | `integer` (nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "miner_hotkey_ss58": {
      "title": "Miner Hotkey Ss58",
      "type": "string"
    },
    "provider_credentials": {
      "additionalProperties": {
        "$ref": "#/components/schemas/MinerProviderCredentialStatusModel"
      },
      "title": "Provider Credentials",
      "type": "object"
    },
    "task_retry_count": {
      "title": "Task Retry Count",
      "type": "integer"
    },
    "uid": {
      "anyOf": [
        {
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "title": "Uid"
    }
  },
  "required": [
    "miner_hotkey_ss58",
    "uid",
    "task_retry_count",
    "provider_credentials"
  ],
  "title": "MinerConfigResponse",
  "type": "object"
}
```

</details>

<a id="model-minerprovidercredentialstatusmodel"></a>
### Model: MinerProviderCredentialStatusModel

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `created_at` |  |  | req | `string` (format: date-time; nullable) |
| `exists` |  |  | req | `boolean` |
| `provider` |  |  | req | `string` |
| `updated_at` |  |  | req | `string` (format: date-time; nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "created_at": {
      "anyOf": [
        {
          "format": "date-time",
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Created At"
    },
    "exists": {
      "title": "Exists",
      "type": "boolean"
    },
    "provider": {
      "title": "Provider",
      "type": "string"
    },
    "updated_at": {
      "anyOf": [
        {
          "format": "date-time",
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Updated At"
    }
  },
  "required": [
    "provider",
    "exists",
    "created_at",
    "updated_at"
  ],
  "title": "MinerProviderCredentialStatusModel",
  "type": "object"
}
```

</details>

<a id="model-minertask"></a>
### Model: MinerTask

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `budget_usd` |  |  | opt | `number` (default: 0.5) |
| `query` |  |  | req | [Query](#model-query) |
|  | `fast` |  | opt | `boolean` (default: False) |
|  | `output_schema` |  | opt | [JsonObject-Input](#model-jsonobject-input) (nullable) |
|  | `text` |  | req | `string` |
| `reference_answer` |  |  | req | [ReferenceAnswer](#model-referenceanswer) |
|  | `citations` |  | opt | array[[AnswerCitation](#model-answercitation) (nullable)] (nullable) |
|  |  | `excerpts` | opt | array[[CitationExcerpt](#model-citationexcerpt)] (default: []) |
|  |  | `title` | opt | `string` (nullable) |
|  |  | `url` | req | `string` |
|  | `note` |  | opt | `string` (nullable) |
|  | `rubric` |  | opt | [ReferenceAnswerRubric](#model-referenceanswerrubric) (nullable) |
|  |  | `answer_components` | opt | array[`string`] (default: []) |
|  |  | `projection_spec` | opt | [StructuredOutputProjectionSpec](#model-structuredoutputprojectionspec) (nullable) |
|  |  | `scope` | opt | `string` (nullable) |
|  | `text` |  | req | `string` |
| `task_id` |  |  | req | `string` (format: uuid) |
| `timeout_seconds` |  |  | opt | `integer` (default: 300) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "budget_usd": {
      "default": 0.5,
      "minimum": 0.0,
      "title": "Budget Usd",
      "type": "number"
    },
    "query": {
      "$ref": "#/components/schemas/Query"
    },
    "reference_answer": {
      "$ref": "#/components/schemas/ReferenceAnswer"
    },
    "task_id": {
      "format": "uuid",
      "title": "Task Id",
      "type": "string"
    },
    "timeout_seconds": {
      "default": 300,
      "exclusiveMinimum": 0.0,
      "title": "Timeout Seconds",
      "type": "integer"
    }
  },
  "required": [
    "task_id",
    "query",
    "reference_answer"
  ],
  "title": "MinerTask",
  "type": "object"
}
```

</details>

<a id="model-minertaskattemptauditpayload"></a>
### Model: MinerTaskAttemptAuditPayload

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `artifact_id` |  |  | req | `string` (format: uuid) |
| `attempt_number` |  |  | req | `integer` |
| `batch_id` |  |  | req | `string` (format: uuid) |
| `delivery_failure_detail` |  |  | opt | [FailureDetailPayload](#model-failuredetailpayload) (nullable) |
|  | `artifact_id` |  | opt | `string` (format: uuid; nullable) |
|  | `error_code` |  | req | `string` |
|  | `error_message` |  | req | `string` |
|  | `exception_type` |  | opt | `string` (nullable) |
|  | `occurred_at` |  | req | `string` (format: date-time) |
|  | `sandbox_diagnostics` |  | opt | [SandboxFailureDiagnostics](#model-sandboxfailurediagnostics) (nullable) |
|  |  | `container_id` | opt | `string` (nullable) |
|  |  | `container_name` | opt | `string` (nullable) |
|  |  | `docker_inspect_error_tail` | opt | `string` (nullable) |
|  |  | `docker_logs_error_tail` | opt | `string` (nullable) |
|  |  | `docker_logs_tail` | opt | `string` (nullable) |
|  |  | `error_text` | opt | `string` (nullable) |
|  |  | `exit_code` | opt | `integer` (nullable) |
|  |  | `image` | opt | `string` (nullable) |
|  |  | `oom_killed` | opt | `boolean` (nullable) |
|  |  | `pull_policy` | opt | `string` (nullable) |
|  |  | `pull_returncode` | opt | `integer` (nullable) |
|  |  | `pull_stderr_tail` | opt | `string` (nullable) |
|  |  | `pull_stdout_tail` | opt | `string` (nullable) |
|  |  | `run_returncode` | opt | `integer` (nullable) |
|  |  | `run_stderr_tail` | opt | `string` (nullable) |
|  |  | `run_stdout_tail` | opt | `string` (nullable) |
|  |  | `state_error` | opt | `string` (nullable) |
|  |  | `status` | opt | `string` (nullable) |
|  | `task_id` |  | opt | `string` (format: uuid; nullable) |
|  | `traceback` |  | opt | `string` (nullable) |
|  | `uid` |  | opt | `integer` (nullable) |
| `diagnostics` |  |  | opt | [MinerTaskAttemptDiagnosticsPayload](#model-minertaskattemptdiagnosticspayload) (nullable) |
|  | `elapsed_ms` |  | opt | `number` (nullable) |
|  | `failure_owner` |  | opt | `string` (nullable) |
|  | `phase` |  | req | `string` |
|  | `platform_tool_activity_observed` |  | opt | `boolean` (default: False) |
|  | `timeout_owner` |  | opt | `string` (nullable) |
| `error_code` |  |  | opt | `string` (nullable) |
| `error_summary_code` |  |  | opt | `string` (nullable) |
| `execution_log` |  |  | opt | array[[ToolCall-Input](#model-toolcall-input)] (default: []) |
|  | `details` |  | req | [ToolCallDetails-Input](#model-toolcalldetails-input) |
|  |  | `actual_cost_provider` | opt | `string` (nullable) |
|  |  | `actual_cost_usd` | opt | `number` (nullable) |
|  |  | `cost_usd` | opt | `number` (nullable) |
|  |  | `execution` | opt | [ToolExecutionFacts](#model-toolexecutionfacts) (nullable) |
|  |  | `extra` | opt | `object` (nullable) |
|  |  | `reference_cost_usd` | opt | `number` (nullable) |
|  |  | `request_hash` | req | `string` |
|  |  | `request_payload` | opt | [JsonValue-Input](#model-jsonvalue-input) (nullable) |
|  |  | `response_hash` | opt | `string` (nullable) |
|  |  | `response_payload` | opt | [JsonValue-Input](#model-jsonvalue-input) (nullable) |
|  |  | `result_policy` | opt | [ToolResultPolicy](#model-toolresultpolicy) (default: log_only) |
|  |  | `results` | opt | array[[ToolResult-Input](#model-toolresult-input)] (default: []) |
|  | `issued_at` |  | req | `string` (format: date-time) |
|  | `outcome` |  | req | [ToolCallOutcome](#model-toolcalloutcome) |
|  | `receipt_id` |  | req | `string` |
|  | `session_id` |  | req | `string` (format: uuid) |
|  | `tool` |  | req | `string` (enum: [search_web, search_ai, fetch_page, embed_text, rerank, decision_query, llm_chat, test_tool, tooling_info]) |
|  | `uid` |  | req | `integer` |
| `finished_at` |  |  | req | `string` (format: date-time) |
| `max_attempts` |  |  | req | `integer` |
| `miner_hotkey_ss58` |  |  | req | `string` |
| `retry_decision` |  |  | req | [MinerTaskAttemptRetryDecision](#model-minertaskattemptretrydecision) |
| `started_at` |  |  | req | `string` (format: date-time) |
| `status` |  |  | req | [MinerTaskAttemptStatus](#model-minertaskattemptstatus) |
| `task_id` |  |  | req | `string` (format: uuid) |
| `terminal_effect` |  |  | req | [MinerTaskAttemptTerminalEffect](#model-minertaskattemptterminaleffect) (nullable) |
| `uid` |  |  | req | `integer` |
| `validator_session_id` |  |  | req | `string` (format: uuid) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "artifact_id": {
      "format": "uuid",
      "title": "Artifact Id",
      "type": "string"
    },
    "attempt_number": {
      "minimum": 1.0,
      "title": "Attempt Number",
      "type": "integer"
    },
    "batch_id": {
      "format": "uuid",
      "title": "Batch Id",
      "type": "string"
    },
    "delivery_failure_detail": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/FailureDetailPayload"
        },
        {
          "type": "null"
        }
      ]
    },
    "diagnostics": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/MinerTaskAttemptDiagnosticsPayload"
        },
        {
          "type": "null"
        }
      ]
    },
    "error_code": {
      "anyOf": [
        {
          "maxLength": 128,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Error Code"
    },
    "error_summary_code": {
      "anyOf": [
        {
          "maxLength": 128,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Error Summary Code"
    },
    "execution_log": {
      "default": [],
      "items": {
        "$ref": "#/components/schemas/ToolCall-Input"
      },
      "title": "Execution Log",
      "type": "array"
    },
    "finished_at": {
      "format": "date-time",
      "title": "Finished At",
      "type": "string"
    },
    "max_attempts": {
      "minimum": 1.0,
      "title": "Max Attempts",
      "type": "integer"
    },
    "miner_hotkey_ss58": {
      "minLength": 1,
      "title": "Miner Hotkey Ss58",
      "type": "string"
    },
    "retry_decision": {
      "$ref": "#/components/schemas/MinerTaskAttemptRetryDecision"
    },
    "started_at": {
      "format": "date-time",
      "title": "Started At",
      "type": "string"
    },
    "status": {
      "$ref": "#/components/schemas/MinerTaskAttemptStatus"
    },
    "task_id": {
      "format": "uuid",
      "title": "Task Id",
      "type": "string"
    },
    "terminal_effect": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/MinerTaskAttemptTerminalEffect"
        },
        {
          "type": "null"
        }
      ]
    },
    "uid": {
      "minimum": 0.0,
      "title": "Uid",
      "type": "integer"
    },
    "validator_session_id": {
      "format": "uuid",
      "title": "Validator Session Id",
      "type": "string"
    }
  },
  "required": [
    "validator_session_id",
    "batch_id",
    "artifact_id",
    "task_id",
    "attempt_number",
    "uid",
    "miner_hotkey_ss58",
    "started_at",
    "finished_at",
    "status",
    "retry_decision",
    "terminal_effect",
    "max_attempts"
  ],
  "title": "MinerTaskAttemptAuditPayload",
  "type": "object"
}
```

</details>

<a id="model-minertaskattemptdiagnosticspayload"></a>
### Model: MinerTaskAttemptDiagnosticsPayload

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `elapsed_ms` |  |  | opt | `number` (nullable) |
| `failure_owner` |  |  | opt | `string` (nullable) |
| `phase` |  |  | req | `string` |
| `platform_tool_activity_observed` |  |  | opt | `boolean` (default: False) |
| `timeout_owner` |  |  | opt | `string` (nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "elapsed_ms": {
      "anyOf": [
        {
          "minimum": 0.0,
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Elapsed Ms"
    },
    "failure_owner": {
      "anyOf": [
        {
          "maxLength": 128,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Failure Owner"
    },
    "phase": {
      "maxLength": 128,
      "minLength": 1,
      "title": "Phase",
      "type": "string"
    },
    "platform_tool_activity_observed": {
      "default": false,
      "title": "Platform Tool Activity Observed",
      "type": "boolean"
    },
    "timeout_owner": {
      "anyOf": [
        {
          "maxLength": 128,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Timeout Owner"
    }
  },
  "required": [
    "phase"
  ],
  "title": "MinerTaskAttemptDiagnosticsPayload",
  "type": "object"
}
```

</details>

<a id="model-minertaskattemptidentitypayload"></a>
### Model: MinerTaskAttemptIdentityPayload

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `artifact_id` |  |  | req | `string` (format: uuid) |
| `attempt_number` |  |  | req | `integer` |
| `batch_id` |  |  | req | `string` (format: uuid) |
| `task_id` |  |  | req | `string` (format: uuid) |
| `validator_session_id` |  |  | opt | `string` (format: uuid; nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "artifact_id": {
      "format": "uuid",
      "title": "Artifact Id",
      "type": "string"
    },
    "attempt_number": {
      "minimum": 1.0,
      "title": "Attempt Number",
      "type": "integer"
    },
    "batch_id": {
      "format": "uuid",
      "title": "Batch Id",
      "type": "string"
    },
    "task_id": {
      "format": "uuid",
      "title": "Task Id",
      "type": "string"
    },
    "validator_session_id": {
      "anyOf": [
        {
          "format": "uuid",
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Validator Session Id"
    }
  },
  "required": [
    "batch_id",
    "artifact_id",
    "task_id",
    "attempt_number"
  ],
  "title": "MinerTaskAttemptIdentityPayload",
  "type": "object"
}
```

</details>

<a id="model-minertaskattemptretrydecision"></a>
### Model: MinerTaskAttemptRetryDecision

(no documented fields)

<details>
<summary>JSON schema</summary>

```json
{
  "enum": [
    "will_retry",
    "will_not_retry"
  ],
  "title": "MinerTaskAttemptRetryDecision",
  "type": "string"
}
```

</details>

<a id="model-minertaskattemptstatus"></a>
### Model: MinerTaskAttemptStatus

(no documented fields)

<details>
<summary>JSON schema</summary>

```json
{
  "enum": [
    "succeeded",
    "failed"
  ],
  "title": "MinerTaskAttemptStatus",
  "type": "string"
}
```

</details>

<a id="model-minertaskattemptterminaleffect"></a>
### Model: MinerTaskAttemptTerminalEffect

(no documented fields)

<details>
<summary>JSON schema</summary>

```json
{
  "enum": [
    "task_result",
    "delivery_failure",
    "attempt_failure"
  ],
  "title": "MinerTaskAttemptTerminalEffect",
  "type": "string"
}
```

</details>

<a id="model-minertaskbatchartifactmodel"></a>
### Model: MinerTaskBatchArtifactModel

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `artifact_id` |  |  | req | `string` (format: uuid) |
| `content_hash` |  |  | req | `string` |
| `miner_hotkey_ss58` |  |  | req | `string` |
| `size_bytes` |  |  | req | `integer` |
| `submitted_at` |  |  | req | `string` (format: date-time) |
| `task_retry_count` |  |  | req | `integer` |
| `uid` |  |  | req | `integer` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "artifact_id": {
      "format": "uuid",
      "title": "Artifact Id",
      "type": "string"
    },
    "content_hash": {
      "title": "Content Hash",
      "type": "string"
    },
    "miner_hotkey_ss58": {
      "title": "Miner Hotkey Ss58",
      "type": "string"
    },
    "size_bytes": {
      "title": "Size Bytes",
      "type": "integer"
    },
    "submitted_at": {
      "format": "date-time",
      "title": "Submitted At",
      "type": "string"
    },
    "task_retry_count": {
      "title": "Task Retry Count",
      "type": "integer"
    },
    "uid": {
      "title": "Uid",
      "type": "integer"
    }
  },
  "required": [
    "uid",
    "artifact_id",
    "content_hash",
    "size_bytes",
    "submitted_at",
    "miner_hotkey_ss58",
    "task_retry_count"
  ],
  "title": "MinerTaskBatchArtifactModel",
  "type": "object"
}
```

</details>

<a id="model-minertaskbatchmodel"></a>
### Model: MinerTaskBatchModel

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `artifacts` |  |  | req | array[[MinerTaskBatchArtifactModel](#model-minertaskbatchartifactmodel)] |
|  | `artifact_id` |  | req | `string` (format: uuid) |
|  | `content_hash` |  | req | `string` |
|  | `miner_hotkey_ss58` |  | req | `string` |
|  | `size_bytes` |  | req | `integer` |
|  | `submitted_at` |  | req | `string` (format: date-time) |
|  | `task_retry_count` |  | req | `integer` |
|  | `uid` |  | req | `integer` |
| `batch_id` |  |  | req | `string` (format: uuid) |
| `champion_artifact_id` |  |  | req | `string` (format: uuid; nullable) |
| `completed_at` |  |  | opt | `string` (format: date-time; nullable) |
| `created_at` |  |  | req | `string` (format: date-time) |
| `cutoff_at` |  |  | req | `string` (format: date-time) |
| `failed_at` |  |  | opt | `string` (format: date-time; nullable) |
| `tasks` |  |  | req | array[[MinerTask](#model-minertask)] |
|  | `budget_usd` |  | opt | `number` (default: 0.5) |
|  | `query` |  | req | [Query](#model-query) |
|  |  | `fast` | opt | `boolean` (default: False) |
|  |  | `output_schema` | opt | [JsonObject-Input](#model-jsonobject-input) (nullable) |
|  |  | `text` | req | `string` |
|  | `reference_answer` |  | req | [ReferenceAnswer](#model-referenceanswer) |
|  |  | `citations` | opt | array[[AnswerCitation](#model-answercitation) (nullable)] (nullable) |
|  |  | `note` | opt | `string` (nullable) |
|  |  | `rubric` | opt | [ReferenceAnswerRubric](#model-referenceanswerrubric) (nullable) |
|  |  | `text` | req | `string` |
|  | `task_id` |  | req | `string` (format: uuid) |
|  | `timeout_seconds` |  | opt | `integer` (default: 300) |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "artifacts": {
      "items": {
        "$ref": "#/components/schemas/MinerTaskBatchArtifactModel"
      },
      "title": "Artifacts",
      "type": "array"
    },
    "batch_id": {
      "format": "uuid",
      "title": "Batch Id",
      "type": "string"
    },
    "champion_artifact_id": {
      "anyOf": [
        {
          "format": "uuid",
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Champion Artifact Id"
    },
    "completed_at": {
      "anyOf": [
        {
          "format": "date-time",
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Completed At"
    },
    "created_at": {
      "format": "date-time",
      "title": "Created At",
      "type": "string"
    },
    "cutoff_at": {
      "format": "date-time",
      "title": "Cutoff At",
      "type": "string"
    },
    "failed_at": {
      "anyOf": [
        {
          "format": "date-time",
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Failed At"
    },
    "tasks": {
      "items": {
        "$ref": "#/components/schemas/MinerTask"
      },
      "title": "Tasks",
      "type": "array"
    }
  },
  "required": [
    "batch_id",
    "cutoff_at",
    "created_at",
    "tasks",
    "artifacts",
    "champion_artifact_id"
  ],
  "title": "MinerTaskBatchModel",
  "type": "object"
}
```

</details>

<a id="model-minertaskerrorcode"></a>
### Model: MinerTaskErrorCode

(no documented fields)

<details>
<summary>JSON schema</summary>

```json
{
  "enum": [
    "artifact_breaker_tripped",
    "artifact_fetch_failed",
    "artifact_hash_mismatch",
    "artifact_setup_failed",
    "artifact_size_invalid",
    "artifact_staging_failed",
    "batch_execution_failed",
    "miner_response_invalid",
    "miner_unhandled_exception",
    "never_ran",
    "platform_tool_proxy_denied",
    "platform_tool_proxy_grant_failed",
    "progress_snapshot_failed",
    "provider_batch_failure",
    "sandbox_failed",
    "sandbox_invocation_failed",
    "sandbox_oom_affected",
    "sandbox_start_failed",
    "scoring_llm_retry_exhausted",
    "script_validation_failed",
    "session_budget_exhausted",
    "timeout_inconclusive",
    "timeout_miner_owned",
    "tool_provider_failed",
    "unexpected_validator_failure",
    "validator_failed",
    "validator_internal_timeout",
    "validator_timeout"
  ],
  "title": "MinerTaskErrorCode",
  "type": "string"
}
```

</details>

<a id="model-minertaskexecutioninput"></a>
### Model: MinerTaskExecutionInput

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `budget_usd` |  |  | opt | `number` (default: 0.5) |
| `query` |  |  | req | [Query](#model-query) |
|  | `fast` |  | opt | `boolean` (default: False) |
|  | `output_schema` |  | opt | [JsonObject-Input](#model-jsonobject-input) (nullable) |
|  | `text` |  | req | `string` |
| `task_id` |  |  | req | `string` (format: uuid) |
| `timeout_seconds` |  |  | opt | `integer` (default: 300) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "description": "Query and execution limits, without an evaluation reference.",
  "properties": {
    "budget_usd": {
      "default": 0.5,
      "minimum": 0.0,
      "title": "Budget Usd",
      "type": "number"
    },
    "query": {
      "$ref": "#/components/schemas/Query"
    },
    "task_id": {
      "format": "uuid",
      "title": "Task Id",
      "type": "string"
    },
    "timeout_seconds": {
      "default": 300,
      "exclusiveMinimum": 0.0,
      "title": "Timeout Seconds",
      "type": "integer"
    }
  },
  "required": [
    "task_id",
    "query"
  ],
  "title": "MinerTaskExecutionInput",
  "type": "object"
}
```

</details>

<a id="model-minertaskresultoutcome"></a>
### Model: MinerTaskResultOutcome

(no documented fields)

<details>
<summary>JSON schema</summary>

```json
{
  "enum": [
    "accepted",
    "rejected"
  ],
  "title": "MinerTaskResultOutcome",
  "type": "string"
}
```

</details>

<a id="model-minertaskresultreasoncode"></a>
### Model: MinerTaskResultReasonCode

(no documented fields)

<details>
<summary>JSON schema</summary>

```json
{
  "enum": [
    "already_accepted",
    "stale_attempt",
    "conflicting_replay",
    "invalid_attempt",
    "invalid_state"
  ],
  "title": "MinerTaskResultReasonCode",
  "type": "string"
}
```

</details>

<a id="model-minertaskrunrequest"></a>
### Model: MinerTaskRunRequest

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `batch_id` |  |  | req | `string` (format: uuid) |
| `execution_log` |  |  | opt | array[[ToolCall-Input](#model-toolcall-input)] (default: []) |
|  | `details` |  | req | [ToolCallDetails-Input](#model-toolcalldetails-input) |
|  |  | `actual_cost_provider` | opt | `string` (nullable) |
|  |  | `actual_cost_usd` | opt | `number` (nullable) |
|  |  | `cost_usd` | opt | `number` (nullable) |
|  |  | `execution` | opt | [ToolExecutionFacts](#model-toolexecutionfacts) (nullable) |
|  |  | `extra` | opt | `object` (nullable) |
|  |  | `reference_cost_usd` | opt | `number` (nullable) |
|  |  | `request_hash` | req | `string` |
|  |  | `request_payload` | opt | [JsonValue-Input](#model-jsonvalue-input) (nullable) |
|  |  | `response_hash` | opt | `string` (nullable) |
|  |  | `response_payload` | opt | [JsonValue-Input](#model-jsonvalue-input) (nullable) |
|  |  | `result_policy` | opt | [ToolResultPolicy](#model-toolresultpolicy) (default: log_only) |
|  |  | `results` | opt | array[[ToolResult-Input](#model-toolresult-input)] (default: []) |
|  | `issued_at` |  | req | `string` (format: date-time) |
|  | `outcome` |  | req | [ToolCallOutcome](#model-toolcalloutcome) |
|  | `receipt_id` |  | req | `string` |
|  | `session_id` |  | req | `string` (format: uuid) |
|  | `tool` |  | req | `string` (enum: [search_web, search_ai, fetch_page, embed_text, rerank, decision_query, llm_chat, test_tool, tooling_info]) |
|  | `uid` |  | req | `integer` |
| `run` |  |  | req | [MinerTaskRunSection](#model-minertaskrunsection) |
|  | `artifact_id` |  | req | `string` (format: uuid) |
|  | `completed_at` |  | opt | `string` (format: date-time; nullable) |
|  | `rejected_response` |  | opt | `string` (nullable) |
|  | `response` |  | opt | [Response](#model-response) (nullable) |
|  |  | `citations` | opt | array[[AnswerCitation](#model-answercitation) (nullable)] (nullable) |
|  |  | `note` | opt | `string` (nullable) |
|  |  | `output` | opt | [JsonValue-Input](#model-jsonvalue-input) (nullable) |
|  |  | `text` | opt | `string` (nullable) |
|  | `task_id` |  | req | `string` (format: uuid) |
| `score` |  |  | opt | `number` (nullable) |
| `session` |  |  | req | [SessionModel](#model-sessionmodel) |
|  | `expires_at` |  | req | `string` |
|  | `issued_at` |  | req | `string` |
|  | `session_id` |  | req | `string` (format: uuid) |
|  | `status` |  | req | `string` |
|  | `uid` |  | req | `integer` |
| `specifics` |  |  | req | [EvaluationDetails](#model-evaluationdetails) |
|  | `elapsed_ms` |  | opt | `number` (nullable) |
|  | `error` |  | opt | [EvaluationError](#model-evaluationerror) (nullable) |
|  |  | `code` | req | [MinerTaskErrorCode](#model-minertaskerrorcode) |
|  |  | `message` | req | `string` |
|  | `score_breakdown` |  | opt | [ScoreBreakdown](#model-scorebreakdown) (nullable) |
|  |  | `comparison_score` | req | `number` |
|  |  | `f1_score` | opt | `number` (nullable) |
|  |  | `f1_score_evidence` | opt | [FastScoreEvidence](#model-fastscoreevidence) (nullable) |
|  |  | `fast_score_evidence` | opt | [FastScoreEvidence](#model-fastscoreevidence) (nullable) |
|  |  | `reasoning` | opt | [ScorerReasoning](#model-scorerreasoning) (nullable) |
|  |  | `scoring_version` | req | `string` |
|  |  | `total_score` | req | `number` |
|  | `scoring_judge_usage` |  | opt | [JudgeUsageSummary](#model-judgeusagesummary) (nullable) |
|  |  | `actual_cost_usd` | req | `number` (nullable) |
|  |  | `call_count` | req | `integer` |
|  |  | `completion_tokens` | req | `integer` |
|  |  | `models` | req | array[[JudgeModelUsage](#model-judgemodelusage)] |
|  |  | `prompt_tokens` | req | `integer` |
|  |  | `reasoning_tokens` | req | `integer` |
|  |  | `total_tokens` | req | `integer` |
|  | `total_tool_usage` |  | opt | [ToolUsageSummary](#model-toolusagesummary) |
|  |  | `actual_cost_by_provider` | opt | `object` |
|  |  | `actual_total_cost_usd` | opt | `number` (nullable) |
|  |  | `decision_reference_cost_by_provider` | opt | `object` |
|  |  | `embedding` | opt | [EmbeddingToolUsageSummary](#model-embeddingtoolusagesummary) |
|  |  | `embedding_cost` | opt | `number` (default: 0.0) |
|  |  | `llm` | opt | [LlmUsageSummary](#model-llmusagesummary) |
|  |  | `llm_cost` | opt | `number` (default: 0.0) |
|  |  | `reference_cost_by_provider` | opt | `object` |
|  |  | `reference_total_cost_usd` | opt | `number` (default: 0.0) |
|  |  | `rerank_reference_cost_by_provider` | opt | `object` |
|  |  | `search_tool` | opt | [SearchToolUsageSummary](#model-searchtoolusagesummary) |
|  |  | `search_tool_cost` | opt | `number` (default: 0.0) |
|  | `trace` |  | opt | [EvaluationTrace](#model-evaluationtrace) (nullable) |
|  |  | `entrypoint_invocation_ms` | opt | `number` (nullable) |
|  |  | `orchestration_ms` | opt | `number` (nullable) |
|  |  | `scoring_judge_attempt_count` | opt | `integer` (nullable) |
|  |  | `scoring_judge_duration_ms` | opt | `number` (nullable) |
|  |  | `scoring_judge_retry_count` | opt | `integer` (nullable) |
|  |  | `scoring_judge_retry_reasons` | opt | array[`string`] (default: []) |
|  |  | `scoring_judge_selected_routes` | opt | array[`string`] (default: []) |
|  |  | `scoring_judge_status` | opt | `string` (enum: [ok, exhausted, failed]; nullable) |
|  |  | `scoring_ms` | opt | `number` (nullable) |
| `usage` |  |  | req | [UsageModel](#model-usagemodel) |
|  | `by_provider` |  | opt | `object` |
|  | `call_count` |  | req | `integer` |
|  | `total_completion_tokens` |  | req | `integer` |
|  | `total_prompt_tokens` |  | req | `integer` |
|  | `total_tokens` |  | req | `integer` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "batch_id": {
      "format": "uuid",
      "title": "Batch Id",
      "type": "string"
    },
    "execution_log": {
      "default": [],
      "items": {
        "$ref": "#/components/schemas/ToolCall-Input"
      },
      "title": "Execution Log",
      "type": "array"
    },
    "run": {
      "$ref": "#/components/schemas/MinerTaskRunSection"
    },
    "score": {
      "anyOf": [
        {
          "maximum": 1.0,
          "minimum": 0.0,
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Score"
    },
    "session": {
      "$ref": "#/components/schemas/SessionModel"
    },
    "specifics": {
      "$ref": "#/components/schemas/EvaluationDetails"
    },
    "usage": {
      "$ref": "#/components/schemas/UsageModel"
    }
  },
  "required": [
    "batch_id",
    "run",
    "usage",
    "session",
    "specifics"
  ],
  "title": "MinerTaskRunRequest",
  "type": "object"
}
```

</details>

<a id="model-minertaskrunsection"></a>
### Model: MinerTaskRunSection

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `artifact_id` |  |  | req | `string` (format: uuid) |
| `completed_at` |  |  | opt | `string` (format: date-time; nullable) |
| `rejected_response` |  |  | opt | `string` (nullable) |
| `response` |  |  | opt | [Response](#model-response) (nullable) |
|  | `citations` |  | opt | array[[AnswerCitation](#model-answercitation) (nullable)] (nullable) |
|  |  | `excerpts` | opt | array[[CitationExcerpt](#model-citationexcerpt)] (default: []) |
|  |  | `title` | opt | `string` (nullable) |
|  |  | `url` | req | `string` |
|  | `note` |  | opt | `string` (nullable) |
|  | `output` |  | opt | [JsonValue-Input](#model-jsonvalue-input) (nullable) |
|  | `text` |  | opt | `string` (nullable) |
| `task_id` |  |  | req | `string` (format: uuid) |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "artifact_id": {
      "format": "uuid",
      "title": "Artifact Id",
      "type": "string"
    },
    "completed_at": {
      "anyOf": [
        {
          "format": "date-time",
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Completed At"
    },
    "rejected_response": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Rejected Response"
    },
    "response": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/Response"
        },
        {
          "type": "null"
        }
      ]
    },
    "task_id": {
      "format": "uuid",
      "title": "Task Id",
      "type": "string"
    }
  },
  "required": [
    "artifact_id",
    "task_id"
  ],
  "title": "MinerTaskRunSection",
  "type": "object"
}
```

</details>

<a id="model-minertaskworkartifactpayload"></a>
### Model: MinerTaskWorkArtifactPayload

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `artifact_id` |  |  | req | `string` (format: uuid) |
| `content_hash` |  |  | req | `string` |
| `miner_hotkey_ss58` |  |  | opt | `string` (nullable) |
| `size_bytes` |  |  | req | `integer` |
| `uid` |  |  | req | `integer` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "artifact_id": {
      "format": "uuid",
      "title": "Artifact Id",
      "type": "string"
    },
    "content_hash": {
      "minLength": 1,
      "title": "Content Hash",
      "type": "string"
    },
    "miner_hotkey_ss58": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Miner Hotkey Ss58"
    },
    "size_bytes": {
      "minimum": 0.0,
      "title": "Size Bytes",
      "type": "integer"
    },
    "uid": {
      "minimum": 0.0,
      "title": "Uid",
      "type": "integer"
    }
  },
  "required": [
    "artifact_id",
    "uid",
    "content_hash",
    "size_bytes"
  ],
  "title": "MinerTaskWorkArtifactPayload",
  "type": "object"
}
```

</details>

<a id="model-minertaskworkassignmentpayload"></a>
### Model: MinerTaskWorkAssignmentPayload

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `artifact` |  |  | req | [MinerTaskWorkArtifactPayload](#model-minertaskworkartifactpayload) |
|  | `artifact_id` |  | req | `string` (format: uuid) |
|  | `content_hash` |  | req | `string` |
|  | `miner_hotkey_ss58` |  | opt | `string` (nullable) |
|  | `size_bytes` |  | req | `integer` |
|  | `uid` |  | req | `integer` |
| `assignment_token` |  |  | req | `string` |
| `attempt_number` |  |  | req | `integer` |
| `batch_id` |  |  | req | `string` (format: uuid) |
| `input_manifest_grant` |  |  | opt | `string` (nullable) |
| `max_attempts` |  |  | req | `integer` |
| `task` |  |  | req | [MinerTaskExecutionInput](#model-minertaskexecutioninput) |
|  | `budget_usd` |  | opt | `number` (default: 0.5) |
|  | `query` |  | req | [Query](#model-query) |
|  |  | `fast` | opt | `boolean` (default: False) |
|  |  | `output_schema` | opt | [JsonObject-Input](#model-jsonobject-input) (nullable) |
|  |  | `text` | req | `string` |
|  | `task_id` |  | req | `string` (format: uuid) |
|  | `timeout_seconds` |  | opt | `integer` (default: 300) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "artifact": {
      "$ref": "#/components/schemas/MinerTaskWorkArtifactPayload"
    },
    "assignment_token": {
      "minLength": 1,
      "title": "Assignment Token",
      "type": "string"
    },
    "attempt_number": {
      "minimum": 1.0,
      "title": "Attempt Number",
      "type": "integer"
    },
    "batch_id": {
      "format": "uuid",
      "title": "Batch Id",
      "type": "string"
    },
    "input_manifest_grant": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Input Manifest Grant"
    },
    "max_attempts": {
      "minimum": 1.0,
      "title": "Max Attempts",
      "type": "integer"
    },
    "task": {
      "$ref": "#/components/schemas/MinerTaskExecutionInput"
    }
  },
  "required": [
    "batch_id",
    "artifact",
    "task",
    "attempt_number",
    "max_attempts",
    "assignment_token"
  ],
  "title": "MinerTaskWorkAssignmentPayload",
  "type": "object"
}
```

</details>

<a id="model-minertaskworkexecutionenvelope"></a>
### Model: MinerTaskWorkExecutionEnvelope

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `artifact_id` |  |  | req | `string` (format: uuid) |
| `attempt_number` |  |  | req | `integer` |
| `batch_id` |  |  | req | `string` (format: uuid) |
| `execution_completed_at` |  |  | req | `string` (format: date-time) |
| `execution_log` |  |  | opt | array[[ToolCall-Input](#model-toolcall-input)] (default: []) |
|  | `details` |  | req | [ToolCallDetails-Input](#model-toolcalldetails-input) |
|  |  | `actual_cost_provider` | opt | `string` (nullable) |
|  |  | `actual_cost_usd` | opt | `number` (nullable) |
|  |  | `cost_usd` | opt | `number` (nullable) |
|  |  | `execution` | opt | [ToolExecutionFacts](#model-toolexecutionfacts) (nullable) |
|  |  | `extra` | opt | `object` (nullable) |
|  |  | `reference_cost_usd` | opt | `number` (nullable) |
|  |  | `request_hash` | req | `string` |
|  |  | `request_payload` | opt | [JsonValue-Input](#model-jsonvalue-input) (nullable) |
|  |  | `response_hash` | opt | `string` (nullable) |
|  |  | `response_payload` | opt | [JsonValue-Input](#model-jsonvalue-input) (nullable) |
|  |  | `result_policy` | opt | [ToolResultPolicy](#model-toolresultpolicy) (default: log_only) |
|  |  | `results` | opt | array[[ToolResult-Input](#model-toolresult-input)] (default: []) |
|  | `issued_at` |  | req | `string` (format: date-time) |
|  | `outcome` |  | req | [ToolCallOutcome](#model-toolcalloutcome) |
|  | `receipt_id` |  | req | `string` |
|  | `session_id` |  | req | `string` (format: uuid) |
|  | `tool` |  | req | `string` (enum: [search_web, search_ai, fetch_page, embed_text, rerank, decision_query, llm_chat, test_tool, tooling_info]) |
|  | `uid` |  | req | `integer` |
| `miner_hotkey_ss58` |  |  | req | `string` |
| `response` |  |  | req | [Response](#model-response) |
|  | `citations` |  | opt | array[[AnswerCitation](#model-answercitation) (nullable)] (nullable) |
|  |  | `excerpts` | opt | array[[CitationExcerpt](#model-citationexcerpt)] (default: []) |
|  |  | `title` | opt | `string` (nullable) |
|  |  | `url` | req | `string` |
|  | `note` |  | opt | `string` (nullable) |
|  | `output` |  | opt | [JsonValue-Input](#model-jsonvalue-input) (nullable) |
|  | `text` |  | opt | `string` (nullable) |
| `session` |  |  | req | [SessionModel](#model-sessionmodel) |
|  | `expires_at` |  | req | `string` |
|  | `issued_at` |  | req | `string` |
|  | `session_id` |  | req | `string` (format: uuid) |
|  | `status` |  | req | `string` |
|  | `uid` |  | req | `integer` |
| `started_at` |  |  | req | `string` (format: date-time) |
| `task_id` |  |  | req | `string` (format: uuid) |
| `total_tool_usage` |  |  | req | [ToolUsageSummary](#model-toolusagesummary) |
|  | `actual_cost_by_provider` |  | opt | `object` |
|  | `actual_total_cost_usd` |  | opt | `number` (nullable) |
|  | `decision_reference_cost_by_provider` |  | opt | `object` |
|  | `embedding` |  | opt | [EmbeddingToolUsageSummary](#model-embeddingtoolusagesummary) |
|  |  | `actual_cost` | opt | `number` (nullable) |
|  |  | `call_count` | opt | `integer` (default: 0) |
|  |  | `cost` | opt | `number` (default: 0.0) |
|  |  | `reference_cost` | opt | `number` (default: 0.0) |
|  | `embedding_cost` |  | opt | `number` (default: 0.0) |
|  | `llm` |  | opt | [LlmUsageSummary](#model-llmusagesummary) |
|  |  | `actual_cost` | opt | `number` (nullable) |
|  |  | `call_count` | opt | `integer` (default: 0) |
|  |  | `completion_tokens` | opt | `integer` (default: 0) |
|  |  | `cost` | opt | `number` (default: 0.0) |
|  |  | `prompt_tokens` | opt | `integer` (default: 0) |
|  |  | `providers` | opt | `object` |
|  |  | `reasoning_tokens` | opt | `integer` (default: 0) |
|  |  | `reference_cost` | opt | `number` (default: 0.0) |
|  |  | `total_tokens` | opt | `integer` (default: 0) |
|  | `llm_cost` |  | opt | `number` (default: 0.0) |
|  | `reference_cost_by_provider` |  | opt | `object` |
|  | `reference_total_cost_usd` |  | opt | `number` (default: 0.0) |
|  | `rerank_reference_cost_by_provider` |  | opt | `object` |
|  | `search_tool` |  | opt | [SearchToolUsageSummary](#model-searchtoolusagesummary) |
|  |  | `actual_cost` | opt | `number` (nullable) |
|  |  | `call_count` | opt | `integer` (default: 0) |
|  |  | `cost` | opt | `number` (default: 0.0) |
|  |  | `reference_cost` | opt | `number` (default: 0.0) |
|  | `search_tool_cost` |  | opt | `number` (default: 0.0) |
| `trace` |  |  | opt | [EvaluationTrace](#model-evaluationtrace) (nullable) |
|  | `entrypoint_invocation_ms` |  | opt | `number` (nullable) |
|  | `orchestration_ms` |  | opt | `number` (nullable) |
|  | `scoring_judge_attempt_count` |  | opt | `integer` (nullable) |
|  | `scoring_judge_duration_ms` |  | opt | `number` (nullable) |
|  | `scoring_judge_retry_count` |  | opt | `integer` (nullable) |
|  | `scoring_judge_retry_reasons` |  | opt | array[`string`] (default: []) |
|  | `scoring_judge_selected_routes` |  | opt | array[`string`] (default: []) |
|  | `scoring_judge_status` |  | opt | `string` (enum: [ok, exhausted, failed]; nullable) |
|  | `scoring_ms` |  | opt | `number` (nullable) |
| `uid` |  |  | req | `integer` |
| `usage` |  |  | req | [UsageModel](#model-usagemodel) |
|  | `by_provider` |  | opt | `object` |
|  | `call_count` |  | req | `integer` |
|  | `total_completion_tokens` |  | req | `integer` |
|  | `total_prompt_tokens` |  | req | `integer` |
|  | `total_tokens` |  | req | `integer` |
| `validator_session_id` |  |  | req | `string` (format: uuid) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "artifact_id": {
      "format": "uuid",
      "title": "Artifact Id",
      "type": "string"
    },
    "attempt_number": {
      "minimum": 1.0,
      "title": "Attempt Number",
      "type": "integer"
    },
    "batch_id": {
      "format": "uuid",
      "title": "Batch Id",
      "type": "string"
    },
    "execution_completed_at": {
      "format": "date-time",
      "title": "Execution Completed At",
      "type": "string"
    },
    "execution_log": {
      "default": [],
      "items": {
        "$ref": "#/components/schemas/ToolCall-Input"
      },
      "title": "Execution Log",
      "type": "array"
    },
    "miner_hotkey_ss58": {
      "minLength": 1,
      "title": "Miner Hotkey Ss58",
      "type": "string"
    },
    "response": {
      "$ref": "#/components/schemas/Response"
    },
    "session": {
      "$ref": "#/components/schemas/SessionModel"
    },
    "started_at": {
      "format": "date-time",
      "title": "Started At",
      "type": "string"
    },
    "task_id": {
      "format": "uuid",
      "title": "Task Id",
      "type": "string"
    },
    "total_tool_usage": {
      "$ref": "#/components/schemas/ToolUsageSummary"
    },
    "trace": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/EvaluationTrace"
        },
        {
          "type": "null"
        }
      ]
    },
    "uid": {
      "minimum": 0.0,
      "title": "Uid",
      "type": "integer"
    },
    "usage": {
      "$ref": "#/components/schemas/UsageModel"
    },
    "validator_session_id": {
      "format": "uuid",
      "title": "Validator Session Id",
      "type": "string"
    }
  },
  "required": [
    "batch_id",
    "artifact_id",
    "task_id",
    "attempt_number",
    "validator_session_id",
    "uid",
    "miner_hotkey_ss58",
    "started_at",
    "execution_completed_at",
    "response",
    "session",
    "usage",
    "total_tool_usage"
  ],
  "title": "MinerTaskWorkExecutionEnvelope",
  "type": "object"
}
```

</details>

<a id="model-minertaskworkexecutionitemresponse"></a>
### Model: MinerTaskWorkExecutionItemResponse

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `artifact_id` |  |  | req | `string` (format: uuid) |
| `attempt_number` |  |  | req | `integer` |
| `batch_id` |  |  | req | `string` (format: uuid) |
| `canonical` |  |  | req | `boolean` |
| `outcome` |  |  | req | [MinerTaskResultOutcome](#model-minertaskresultoutcome) |
| `reason` |  |  | opt | `string` (nullable) |
| `reason_code` |  |  | opt | [MinerTaskResultReasonCode](#model-minertaskresultreasoncode) (nullable) |
| `task_id` |  |  | req | `string` (format: uuid) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "artifact_id": {
      "format": "uuid",
      "title": "Artifact Id",
      "type": "string"
    },
    "attempt_number": {
      "minimum": 1.0,
      "title": "Attempt Number",
      "type": "integer"
    },
    "batch_id": {
      "format": "uuid",
      "title": "Batch Id",
      "type": "string"
    },
    "canonical": {
      "title": "Canonical",
      "type": "boolean"
    },
    "outcome": {
      "$ref": "#/components/schemas/MinerTaskResultOutcome"
    },
    "reason": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Reason"
    },
    "reason_code": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/MinerTaskResultReasonCode"
        },
        {
          "type": "null"
        }
      ]
    },
    "task_id": {
      "format": "uuid",
      "title": "Task Id",
      "type": "string"
    }
  },
  "required": [
    "batch_id",
    "artifact_id",
    "task_id",
    "attempt_number",
    "outcome",
    "canonical"
  ],
  "title": "MinerTaskWorkExecutionItemResponse",
  "type": "object"
}
```

</details>

<a id="model-minertaskworkexecutionsrequest"></a>
### Model: MinerTaskWorkExecutionsRequest

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `executions` |  |  | opt | array[[MinerTaskWorkExecutionEnvelope](#model-minertaskworkexecutionenvelope)] (default: []) |
|  | `artifact_id` |  | req | `string` (format: uuid) |
|  | `attempt_number` |  | req | `integer` |
|  | `batch_id` |  | req | `string` (format: uuid) |
|  | `execution_completed_at` |  | req | `string` (format: date-time) |
|  | `execution_log` |  | opt | array[[ToolCall-Input](#model-toolcall-input)] (default: []) |
|  |  | `details` | req | [ToolCallDetails-Input](#model-toolcalldetails-input) |
|  |  | `issued_at` | req | `string` (format: date-time) |
|  |  | `outcome` | req | [ToolCallOutcome](#model-toolcalloutcome) |
|  |  | `receipt_id` | req | `string` |
|  |  | `session_id` | req | `string` (format: uuid) |
|  |  | `tool` | req | `string` (enum: [search_web, search_ai, fetch_page, embed_text, rerank, decision_query, llm_chat, test_tool, tooling_info]) |
|  |  | `uid` | req | `integer` |
|  | `miner_hotkey_ss58` |  | req | `string` |
|  | `response` |  | req | [Response](#model-response) |
|  |  | `citations` | opt | array[[AnswerCitation](#model-answercitation) (nullable)] (nullable) |
|  |  | `note` | opt | `string` (nullable) |
|  |  | `output` | opt | [JsonValue-Input](#model-jsonvalue-input) (nullable) |
|  |  | `text` | opt | `string` (nullable) |
|  | `session` |  | req | [SessionModel](#model-sessionmodel) |
|  |  | `expires_at` | req | `string` |
|  |  | `issued_at` | req | `string` |
|  |  | `session_id` | req | `string` (format: uuid) |
|  |  | `status` | req | `string` |
|  |  | `uid` | req | `integer` |
|  | `started_at` |  | req | `string` (format: date-time) |
|  | `task_id` |  | req | `string` (format: uuid) |
|  | `total_tool_usage` |  | req | [ToolUsageSummary](#model-toolusagesummary) |
|  |  | `actual_cost_by_provider` | opt | `object` |
|  |  | `actual_total_cost_usd` | opt | `number` (nullable) |
|  |  | `decision_reference_cost_by_provider` | opt | `object` |
|  |  | `embedding` | opt | [EmbeddingToolUsageSummary](#model-embeddingtoolusagesummary) |
|  |  | `embedding_cost` | opt | `number` (default: 0.0) |
|  |  | `llm` | opt | [LlmUsageSummary](#model-llmusagesummary) |
|  |  | `llm_cost` | opt | `number` (default: 0.0) |
|  |  | `reference_cost_by_provider` | opt | `object` |
|  |  | `reference_total_cost_usd` | opt | `number` (default: 0.0) |
|  |  | `rerank_reference_cost_by_provider` | opt | `object` |
|  |  | `search_tool` | opt | [SearchToolUsageSummary](#model-searchtoolusagesummary) |
|  |  | `search_tool_cost` | opt | `number` (default: 0.0) |
|  | `trace` |  | opt | [EvaluationTrace](#model-evaluationtrace) (nullable) |
|  |  | `entrypoint_invocation_ms` | opt | `number` (nullable) |
|  |  | `orchestration_ms` | opt | `number` (nullable) |
|  |  | `scoring_judge_attempt_count` | opt | `integer` (nullable) |
|  |  | `scoring_judge_duration_ms` | opt | `number` (nullable) |
|  |  | `scoring_judge_retry_count` | opt | `integer` (nullable) |
|  |  | `scoring_judge_retry_reasons` | opt | array[`string`] (default: []) |
|  |  | `scoring_judge_selected_routes` | opt | array[`string`] (default: []) |
|  |  | `scoring_judge_status` | opt | `string` (enum: [ok, exhausted, failed]; nullable) |
|  |  | `scoring_ms` | opt | `number` (nullable) |
|  | `uid` |  | req | `integer` |
|  | `usage` |  | req | [UsageModel](#model-usagemodel) |
|  |  | `by_provider` | opt | `object` |
|  |  | `call_count` | req | `integer` |
|  |  | `total_completion_tokens` | req | `integer` |
|  |  | `total_prompt_tokens` | req | `integer` |
|  |  | `total_tokens` | req | `integer` |
|  | `validator_session_id` |  | req | `string` (format: uuid) |
| `owner_generation` |  |  | opt | `integer` (nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "executions": {
      "default": [],
      "items": {
        "$ref": "#/components/schemas/MinerTaskWorkExecutionEnvelope"
      },
      "title": "Executions",
      "type": "array"
    },
    "owner_generation": {
      "anyOf": [
        {
          "minimum": 0.0,
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "title": "Owner Generation"
    }
  },
  "title": "MinerTaskWorkExecutionsRequest",
  "type": "object"
}
```

</details>

<a id="model-minertaskworkexecutionsresponse"></a>
### Model: MinerTaskWorkExecutionsResponse

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `executions` |  |  | opt | array[[MinerTaskWorkExecutionItemResponse](#model-minertaskworkexecutionitemresponse)] (default: []) |
|  | `artifact_id` |  | req | `string` (format: uuid) |
|  | `attempt_number` |  | req | `integer` |
|  | `batch_id` |  | req | `string` (format: uuid) |
|  | `canonical` |  | req | `boolean` |
|  | `outcome` |  | req | [MinerTaskResultOutcome](#model-minertaskresultoutcome) |
|  | `reason` |  | opt | `string` (nullable) |
|  | `reason_code` |  | opt | [MinerTaskResultReasonCode](#model-minertaskresultreasoncode) (nullable) |
|  | `task_id` |  | req | `string` (format: uuid) |
| `server_time` |  |  | req | `string` (format: date-time) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "executions": {
      "default": [],
      "items": {
        "$ref": "#/components/schemas/MinerTaskWorkExecutionItemResponse"
      },
      "title": "Executions",
      "type": "array"
    },
    "server_time": {
      "format": "date-time",
      "title": "Server Time",
      "type": "string"
    }
  },
  "required": [
    "server_time"
  ],
  "title": "MinerTaskWorkExecutionsResponse",
  "type": "object"
}
```

</details>

<a id="model-minertaskworkresultenvelope"></a>
### Model: MinerTaskWorkResultEnvelope

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `artifact_id` |  |  | req | `string` (format: uuid) |
| `attempt_number` |  |  | req | `integer` |
| `batch_id` |  |  | req | `string` (format: uuid) |
| `result` |  |  | opt | [MinerTaskRunRequest](#model-minertaskrunrequest) (nullable) |
|  | `batch_id` |  | req | `string` (format: uuid) |
|  | `execution_log` |  | opt | array[[ToolCall-Input](#model-toolcall-input)] (default: []) |
|  |  | `details` | req | [ToolCallDetails-Input](#model-toolcalldetails-input) |
|  |  | `issued_at` | req | `string` (format: date-time) |
|  |  | `outcome` | req | [ToolCallOutcome](#model-toolcalloutcome) |
|  |  | `receipt_id` | req | `string` |
|  |  | `session_id` | req | `string` (format: uuid) |
|  |  | `tool` | req | `string` (enum: [search_web, search_ai, fetch_page, embed_text, rerank, decision_query, llm_chat, test_tool, tooling_info]) |
|  |  | `uid` | req | `integer` |
|  | `run` |  | req | [MinerTaskRunSection](#model-minertaskrunsection) |
|  |  | `artifact_id` | req | `string` (format: uuid) |
|  |  | `completed_at` | opt | `string` (format: date-time; nullable) |
|  |  | `rejected_response` | opt | `string` (nullable) |
|  |  | `response` | opt | [Response](#model-response) (nullable) |
|  |  | `task_id` | req | `string` (format: uuid) |
|  | `score` |  | opt | `number` (nullable) |
|  | `session` |  | req | [SessionModel](#model-sessionmodel) |
|  |  | `expires_at` | req | `string` |
|  |  | `issued_at` | req | `string` |
|  |  | `session_id` | req | `string` (format: uuid) |
|  |  | `status` | req | `string` |
|  |  | `uid` | req | `integer` |
|  | `specifics` |  | req | [EvaluationDetails](#model-evaluationdetails) |
|  |  | `elapsed_ms` | opt | `number` (nullable) |
|  |  | `error` | opt | [EvaluationError](#model-evaluationerror) (nullable) |
|  |  | `score_breakdown` | opt | [ScoreBreakdown](#model-scorebreakdown) (nullable) |
|  |  | `scoring_judge_usage` | opt | [JudgeUsageSummary](#model-judgeusagesummary) (nullable) |
|  |  | `total_tool_usage` | opt | [ToolUsageSummary](#model-toolusagesummary) |
|  |  | `trace` | opt | [EvaluationTrace](#model-evaluationtrace) (nullable) |
|  | `usage` |  | req | [UsageModel](#model-usagemodel) |
|  |  | `by_provider` | opt | `object` |
|  |  | `call_count` | req | `integer` |
|  |  | `total_completion_tokens` | req | `integer` |
|  |  | `total_prompt_tokens` | req | `integer` |
|  |  | `total_tokens` | req | `integer` |
| `task_id` |  |  | req | `string` (format: uuid) |
| `terminal_attempt` |  |  | req | [MinerTaskAttemptAuditPayload](#model-minertaskattemptauditpayload) |
|  | `artifact_id` |  | req | `string` (format: uuid) |
|  | `attempt_number` |  | req | `integer` |
|  | `batch_id` |  | req | `string` (format: uuid) |
|  | `delivery_failure_detail` |  | opt | [FailureDetailPayload](#model-failuredetailpayload) (nullable) |
|  |  | `artifact_id` | opt | `string` (format: uuid; nullable) |
|  |  | `error_code` | req | `string` |
|  |  | `error_message` | req | `string` |
|  |  | `exception_type` | opt | `string` (nullable) |
|  |  | `occurred_at` | req | `string` (format: date-time) |
|  |  | `sandbox_diagnostics` | opt | [SandboxFailureDiagnostics](#model-sandboxfailurediagnostics) (nullable) |
|  |  | `task_id` | opt | `string` (format: uuid; nullable) |
|  |  | `traceback` | opt | `string` (nullable) |
|  |  | `uid` | opt | `integer` (nullable) |
|  | `diagnostics` |  | opt | [MinerTaskAttemptDiagnosticsPayload](#model-minertaskattemptdiagnosticspayload) (nullable) |
|  |  | `elapsed_ms` | opt | `number` (nullable) |
|  |  | `failure_owner` | opt | `string` (nullable) |
|  |  | `phase` | req | `string` |
|  |  | `platform_tool_activity_observed` | opt | `boolean` (default: False) |
|  |  | `timeout_owner` | opt | `string` (nullable) |
|  | `error_code` |  | opt | `string` (nullable) |
|  | `error_summary_code` |  | opt | `string` (nullable) |
|  | `execution_log` |  | opt | array[[ToolCall-Input](#model-toolcall-input)] (default: []) |
|  |  | `details` | req | [ToolCallDetails-Input](#model-toolcalldetails-input) |
|  |  | `issued_at` | req | `string` (format: date-time) |
|  |  | `outcome` | req | [ToolCallOutcome](#model-toolcalloutcome) |
|  |  | `receipt_id` | req | `string` |
|  |  | `session_id` | req | `string` (format: uuid) |
|  |  | `tool` | req | `string` (enum: [search_web, search_ai, fetch_page, embed_text, rerank, decision_query, llm_chat, test_tool, tooling_info]) |
|  |  | `uid` | req | `integer` |
|  | `finished_at` |  | req | `string` (format: date-time) |
|  | `max_attempts` |  | req | `integer` |
|  | `miner_hotkey_ss58` |  | req | `string` |
|  | `retry_decision` |  | req | [MinerTaskAttemptRetryDecision](#model-minertaskattemptretrydecision) |
|  | `started_at` |  | req | `string` (format: date-time) |
|  | `status` |  | req | [MinerTaskAttemptStatus](#model-minertaskattemptstatus) |
|  | `task_id` |  | req | `string` (format: uuid) |
|  | `terminal_effect` |  | req | [MinerTaskAttemptTerminalEffect](#model-minertaskattemptterminaleffect) (nullable) |
|  | `uid` |  | req | `integer` |
|  | `validator_session_id` |  | req | `string` (format: uuid) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "artifact_id": {
      "format": "uuid",
      "title": "Artifact Id",
      "type": "string"
    },
    "attempt_number": {
      "minimum": 1.0,
      "title": "Attempt Number",
      "type": "integer"
    },
    "batch_id": {
      "format": "uuid",
      "title": "Batch Id",
      "type": "string"
    },
    "result": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/MinerTaskRunRequest"
        },
        {
          "type": "null"
        }
      ]
    },
    "task_id": {
      "format": "uuid",
      "title": "Task Id",
      "type": "string"
    },
    "terminal_attempt": {
      "$ref": "#/components/schemas/MinerTaskAttemptAuditPayload"
    }
  },
  "required": [
    "batch_id",
    "artifact_id",
    "task_id",
    "attempt_number",
    "terminal_attempt"
  ],
  "title": "MinerTaskWorkResultEnvelope",
  "type": "object"
}
```

</details>

<a id="model-minertaskworkresultitemresponse"></a>
### Model: MinerTaskWorkResultItemResponse

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `artifact_id` |  |  | req | `string` (format: uuid) |
| `attempt_number` |  |  | req | `integer` |
| `batch_id` |  |  | req | `string` (format: uuid) |
| `canonical` |  |  | req | `boolean` |
| `outcome` |  |  | req | [MinerTaskResultOutcome](#model-minertaskresultoutcome) |
| `reason` |  |  | opt | `string` (nullable) |
| `reason_code` |  |  | opt | [MinerTaskResultReasonCode](#model-minertaskresultreasoncode) (nullable) |
| `task_id` |  |  | req | `string` (format: uuid) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "artifact_id": {
      "format": "uuid",
      "title": "Artifact Id",
      "type": "string"
    },
    "attempt_number": {
      "minimum": 1.0,
      "title": "Attempt Number",
      "type": "integer"
    },
    "batch_id": {
      "format": "uuid",
      "title": "Batch Id",
      "type": "string"
    },
    "canonical": {
      "title": "Canonical",
      "type": "boolean"
    },
    "outcome": {
      "$ref": "#/components/schemas/MinerTaskResultOutcome"
    },
    "reason": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Reason"
    },
    "reason_code": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/MinerTaskResultReasonCode"
        },
        {
          "type": "null"
        }
      ]
    },
    "task_id": {
      "format": "uuid",
      "title": "Task Id",
      "type": "string"
    }
  },
  "required": [
    "batch_id",
    "artifact_id",
    "task_id",
    "attempt_number",
    "outcome",
    "canonical"
  ],
  "title": "MinerTaskWorkResultItemResponse",
  "type": "object"
}
```

</details>

<a id="model-minertaskworkresultsrequest"></a>
### Model: MinerTaskWorkResultsRequest

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `owner_generation` |  |  | opt | `integer` (nullable) |
| `results` |  |  | opt | array[[MinerTaskWorkResultEnvelope](#model-minertaskworkresultenvelope)] (default: []) |
|  | `artifact_id` |  | req | `string` (format: uuid) |
|  | `attempt_number` |  | req | `integer` |
|  | `batch_id` |  | req | `string` (format: uuid) |
|  | `result` |  | opt | [MinerTaskRunRequest](#model-minertaskrunrequest) (nullable) |
|  |  | `batch_id` | req | `string` (format: uuid) |
|  |  | `execution_log` | opt | array[[ToolCall-Input](#model-toolcall-input)] (default: []) |
|  |  | `run` | req | [MinerTaskRunSection](#model-minertaskrunsection) |
|  |  | `score` | opt | `number` (nullable) |
|  |  | `session` | req | [SessionModel](#model-sessionmodel) |
|  |  | `specifics` | req | [EvaluationDetails](#model-evaluationdetails) |
|  |  | `usage` | req | [UsageModel](#model-usagemodel) |
|  | `task_id` |  | req | `string` (format: uuid) |
|  | `terminal_attempt` |  | req | [MinerTaskAttemptAuditPayload](#model-minertaskattemptauditpayload) |
|  |  | `artifact_id` | req | `string` (format: uuid) |
|  |  | `attempt_number` | req | `integer` |
|  |  | `batch_id` | req | `string` (format: uuid) |
|  |  | `delivery_failure_detail` | opt | [FailureDetailPayload](#model-failuredetailpayload) (nullable) |
|  |  | `diagnostics` | opt | [MinerTaskAttemptDiagnosticsPayload](#model-minertaskattemptdiagnosticspayload) (nullable) |
|  |  | `error_code` | opt | `string` (nullable) |
|  |  | `error_summary_code` | opt | `string` (nullable) |
|  |  | `execution_log` | opt | array[[ToolCall-Input](#model-toolcall-input)] (default: []) |
|  |  | `finished_at` | req | `string` (format: date-time) |
|  |  | `max_attempts` | req | `integer` |
|  |  | `miner_hotkey_ss58` | req | `string` |
|  |  | `retry_decision` | req | [MinerTaskAttemptRetryDecision](#model-minertaskattemptretrydecision) |
|  |  | `started_at` | req | `string` (format: date-time) |
|  |  | `status` | req | [MinerTaskAttemptStatus](#model-minertaskattemptstatus) |
|  |  | `task_id` | req | `string` (format: uuid) |
|  |  | `terminal_effect` | req | [MinerTaskAttemptTerminalEffect](#model-minertaskattemptterminaleffect) (nullable) |
|  |  | `uid` | req | `integer` |
|  |  | `validator_session_id` | req | `string` (format: uuid) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "owner_generation": {
      "anyOf": [
        {
          "minimum": 0.0,
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "title": "Owner Generation"
    },
    "results": {
      "default": [],
      "items": {
        "$ref": "#/components/schemas/MinerTaskWorkResultEnvelope"
      },
      "title": "Results",
      "type": "array"
    }
  },
  "title": "MinerTaskWorkResultsRequest",
  "type": "object"
}
```

</details>

<a id="model-minertaskworkresultsresponse"></a>
### Model: MinerTaskWorkResultsResponse

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `results` |  |  | opt | array[[MinerTaskWorkResultItemResponse](#model-minertaskworkresultitemresponse)] (default: []) |
|  | `artifact_id` |  | req | `string` (format: uuid) |
|  | `attempt_number` |  | req | `integer` |
|  | `batch_id` |  | req | `string` (format: uuid) |
|  | `canonical` |  | req | `boolean` |
|  | `outcome` |  | req | [MinerTaskResultOutcome](#model-minertaskresultoutcome) |
|  | `reason` |  | opt | `string` (nullable) |
|  | `reason_code` |  | opt | [MinerTaskResultReasonCode](#model-minertaskresultreasoncode) (nullable) |
|  | `task_id` |  | req | `string` (format: uuid) |
| `server_time` |  |  | req | `string` (format: date-time) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "results": {
      "default": [],
      "items": {
        "$ref": "#/components/schemas/MinerTaskWorkResultItemResponse"
      },
      "title": "Results",
      "type": "array"
    },
    "server_time": {
      "format": "date-time",
      "title": "Server Time",
      "type": "string"
    }
  },
  "required": [
    "server_time"
  ],
  "title": "MinerTaskWorkResultsResponse",
  "type": "object"
}
```

</details>

<a id="model-minertaskworkscoreableexecutionpayload"></a>
### Model: MinerTaskWorkScoreableExecutionPayload

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `artifact` |  |  | req | [MinerTaskWorkArtifactPayload](#model-minertaskworkartifactpayload) |
|  | `artifact_id` |  | req | `string` (format: uuid) |
|  | `content_hash` |  | req | `string` |
|  | `miner_hotkey_ss58` |  | opt | `string` (nullable) |
|  | `size_bytes` |  | req | `integer` |
|  | `uid` |  | req | `integer` |
| `attempt_number` |  |  | req | `integer` |
| `batch_id` |  |  | req | `string` (format: uuid) |
| `execution_completed_at` |  |  | req | `string` (format: date-time) |
| `max_attempts` |  |  | req | `integer` |
| `miner_hotkey_ss58` |  |  | req | `string` |
| `response` |  |  | req | [Response](#model-response) (nullable) |
|  | `citations` |  | opt | array[[AnswerCitation](#model-answercitation) (nullable)] (nullable) |
|  |  | `excerpts` | opt | array[[CitationExcerpt](#model-citationexcerpt)] (default: []) |
|  |  | `title` | opt | `string` (nullable) |
|  |  | `url` | req | `string` |
|  | `note` |  | opt | `string` (nullable) |
|  | `output` |  | opt | [JsonValue-Input](#model-jsonvalue-input) (nullable) |
|  | `text` |  | opt | `string` (nullable) |
| `scoring_contract` |  |  | opt | `string` (enum: [native-v1, f1-deep-v1]; default: native-v1) |
| `session` |  |  | req | [SessionModel](#model-sessionmodel) |
|  | `expires_at` |  | req | `string` |
|  | `issued_at` |  | req | `string` |
|  | `session_id` |  | req | `string` (format: uuid) |
|  | `status` |  | req | `string` |
|  | `uid` |  | req | `integer` |
| `started_at` |  |  | req | `string` (format: date-time) |
| `task` |  |  | req | [MinerTask](#model-minertask) |
|  | `budget_usd` |  | opt | `number` (default: 0.5) |
|  | `query` |  | req | [Query](#model-query) |
|  |  | `fast` | opt | `boolean` (default: False) |
|  |  | `output_schema` | opt | [JsonObject-Input](#model-jsonobject-input) (nullable) |
|  |  | `text` | req | `string` |
|  | `reference_answer` |  | req | [ReferenceAnswer](#model-referenceanswer) |
|  |  | `citations` | opt | array[[AnswerCitation](#model-answercitation) (nullable)] (nullable) |
|  |  | `note` | opt | `string` (nullable) |
|  |  | `rubric` | opt | [ReferenceAnswerRubric](#model-referenceanswerrubric) (nullable) |
|  |  | `text` | req | `string` |
|  | `task_id` |  | req | `string` (format: uuid) |
|  | `timeout_seconds` |  | opt | `integer` (default: 300) |
| `total_tool_usage` |  |  | req | [ToolUsageSummary](#model-toolusagesummary) |
|  | `actual_cost_by_provider` |  | opt | `object` |
|  | `actual_total_cost_usd` |  | opt | `number` (nullable) |
|  | `decision_reference_cost_by_provider` |  | opt | `object` |
|  | `embedding` |  | opt | [EmbeddingToolUsageSummary](#model-embeddingtoolusagesummary) |
|  |  | `actual_cost` | opt | `number` (nullable) |
|  |  | `call_count` | opt | `integer` (default: 0) |
|  |  | `cost` | opt | `number` (default: 0.0) |
|  |  | `reference_cost` | opt | `number` (default: 0.0) |
|  | `embedding_cost` |  | opt | `number` (default: 0.0) |
|  | `llm` |  | opt | [LlmUsageSummary](#model-llmusagesummary) |
|  |  | `actual_cost` | opt | `number` (nullable) |
|  |  | `call_count` | opt | `integer` (default: 0) |
|  |  | `completion_tokens` | opt | `integer` (default: 0) |
|  |  | `cost` | opt | `number` (default: 0.0) |
|  |  | `prompt_tokens` | opt | `integer` (default: 0) |
|  |  | `providers` | opt | `object` |
|  |  | `reasoning_tokens` | opt | `integer` (default: 0) |
|  |  | `reference_cost` | opt | `number` (default: 0.0) |
|  |  | `total_tokens` | opt | `integer` (default: 0) |
|  | `llm_cost` |  | opt | `number` (default: 0.0) |
|  | `reference_cost_by_provider` |  | opt | `object` |
|  | `reference_total_cost_usd` |  | opt | `number` (default: 0.0) |
|  | `rerank_reference_cost_by_provider` |  | opt | `object` |
|  | `search_tool` |  | opt | [SearchToolUsageSummary](#model-searchtoolusagesummary) |
|  |  | `actual_cost` | opt | `number` (nullable) |
|  |  | `call_count` | opt | `integer` (default: 0) |
|  |  | `cost` | opt | `number` (default: 0.0) |
|  |  | `reference_cost` | opt | `number` (default: 0.0) |
|  | `search_tool_cost` |  | opt | `number` (default: 0.0) |
| `trace` |  |  | opt | [EvaluationTrace](#model-evaluationtrace) (nullable) |
|  | `entrypoint_invocation_ms` |  | opt | `number` (nullable) |
|  | `orchestration_ms` |  | opt | `number` (nullable) |
|  | `scoring_judge_attempt_count` |  | opt | `integer` (nullable) |
|  | `scoring_judge_duration_ms` |  | opt | `number` (nullable) |
|  | `scoring_judge_retry_count` |  | opt | `integer` (nullable) |
|  | `scoring_judge_retry_reasons` |  | opt | array[`string`] (default: []) |
|  | `scoring_judge_selected_routes` |  | opt | array[`string`] (default: []) |
|  | `scoring_judge_status` |  | opt | `string` (enum: [ok, exhausted, failed]; nullable) |
|  | `scoring_ms` |  | opt | `number` (nullable) |
| `uid` |  |  | req | `integer` |
| `usage` |  |  | req | [UsageModel](#model-usagemodel) |
|  | `by_provider` |  | opt | `object` |
|  | `call_count` |  | req | `integer` |
|  | `total_completion_tokens` |  | req | `integer` |
|  | `total_prompt_tokens` |  | req | `integer` |
|  | `total_tokens` |  | req | `integer` |
| `validator_session_id` |  |  | req | `string` (format: uuid) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "artifact": {
      "$ref": "#/components/schemas/MinerTaskWorkArtifactPayload"
    },
    "attempt_number": {
      "minimum": 1.0,
      "title": "Attempt Number",
      "type": "integer"
    },
    "batch_id": {
      "format": "uuid",
      "title": "Batch Id",
      "type": "string"
    },
    "execution_completed_at": {
      "format": "date-time",
      "title": "Execution Completed At",
      "type": "string"
    },
    "max_attempts": {
      "minimum": 1.0,
      "title": "Max Attempts",
      "type": "integer"
    },
    "miner_hotkey_ss58": {
      "minLength": 1,
      "title": "Miner Hotkey Ss58",
      "type": "string"
    },
    "response": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/Response"
        },
        {
          "type": "null"
        }
      ]
    },
    "scoring_contract": {
      "default": "native-v1",
      "enum": [
        "native-v1",
        "f1-deep-v1"
      ],
      "title": "Scoring Contract",
      "type": "string"
    },
    "session": {
      "$ref": "#/components/schemas/SessionModel"
    },
    "started_at": {
      "format": "date-time",
      "title": "Started At",
      "type": "string"
    },
    "task": {
      "$ref": "#/components/schemas/MinerTask"
    },
    "total_tool_usage": {
      "$ref": "#/components/schemas/ToolUsageSummary"
    },
    "trace": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/EvaluationTrace"
        },
        {
          "type": "null"
        }
      ]
    },
    "uid": {
      "minimum": 0.0,
      "title": "Uid",
      "type": "integer"
    },
    "usage": {
      "$ref": "#/components/schemas/UsageModel"
    },
    "validator_session_id": {
      "format": "uuid",
      "title": "Validator Session Id",
      "type": "string"
    }
  },
  "required": [
    "batch_id",
    "artifact",
    "task",
    "attempt_number",
    "max_attempts",
    "validator_session_id",
    "uid",
    "miner_hotkey_ss58",
    "started_at",
    "execution_completed_at",
    "response",
    "session",
    "usage",
    "total_tool_usage"
  ],
  "title": "MinerTaskWorkScoreableExecutionPayload",
  "type": "object"
}
```

</details>

<a id="model-minertaskworkscoreableexecutionsrequest"></a>
### Model: MinerTaskWorkScoreableExecutionsRequest

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `active_scoring` |  |  | opt | array[[MinerTaskAttemptIdentityPayload](#model-minertaskattemptidentitypayload)] (default: []) |
|  | `artifact_id` |  | req | `string` (format: uuid) |
|  | `attempt_number` |  | req | `integer` |
|  | `batch_id` |  | req | `string` (format: uuid) |
|  | `task_id` |  | req | `string` (format: uuid) |
|  | `validator_session_id` |  | opt | `string` (format: uuid; nullable) |
| `limit` |  |  | req | `integer` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "active_scoring": {
      "default": [],
      "items": {
        "$ref": "#/components/schemas/MinerTaskAttemptIdentityPayload"
      },
      "title": "Active Scoring",
      "type": "array"
    },
    "limit": {
      "maximum": 20.0,
      "minimum": 1.0,
      "title": "Limit",
      "type": "integer"
    }
  },
  "required": [
    "limit"
  ],
  "title": "MinerTaskWorkScoreableExecutionsRequest",
  "type": "object"
}
```

</details>

<a id="model-minertaskworkscoreableexecutionsresponse"></a>
### Model: MinerTaskWorkScoreableExecutionsResponse

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `executions` |  |  | opt | array[[MinerTaskWorkScoreableExecutionPayload](#model-minertaskworkscoreableexecutionpayload)] (default: []) |
|  | `artifact` |  | req | [MinerTaskWorkArtifactPayload](#model-minertaskworkartifactpayload) |
|  |  | `artifact_id` | req | `string` (format: uuid) |
|  |  | `content_hash` | req | `string` |
|  |  | `miner_hotkey_ss58` | opt | `string` (nullable) |
|  |  | `size_bytes` | req | `integer` |
|  |  | `uid` | req | `integer` |
|  | `attempt_number` |  | req | `integer` |
|  | `batch_id` |  | req | `string` (format: uuid) |
|  | `execution_completed_at` |  | req | `string` (format: date-time) |
|  | `max_attempts` |  | req | `integer` |
|  | `miner_hotkey_ss58` |  | req | `string` |
|  | `response` |  | req | [Response](#model-response) (nullable) |
|  |  | `citations` | opt | array[[AnswerCitation](#model-answercitation) (nullable)] (nullable) |
|  |  | `note` | opt | `string` (nullable) |
|  |  | `output` | opt | [JsonValue-Input](#model-jsonvalue-input) (nullable) |
|  |  | `text` | opt | `string` (nullable) |
|  | `scoring_contract` |  | opt | `string` (enum: [native-v1, f1-deep-v1]; default: native-v1) |
|  | `session` |  | req | [SessionModel](#model-sessionmodel) |
|  |  | `expires_at` | req | `string` |
|  |  | `issued_at` | req | `string` |
|  |  | `session_id` | req | `string` (format: uuid) |
|  |  | `status` | req | `string` |
|  |  | `uid` | req | `integer` |
|  | `started_at` |  | req | `string` (format: date-time) |
|  | `task` |  | req | [MinerTask](#model-minertask) |
|  |  | `budget_usd` | opt | `number` (default: 0.5) |
|  |  | `query` | req | [Query](#model-query) |
|  |  | `reference_answer` | req | [ReferenceAnswer](#model-referenceanswer) |
|  |  | `task_id` | req | `string` (format: uuid) |
|  |  | `timeout_seconds` | opt | `integer` (default: 300) |
|  | `total_tool_usage` |  | req | [ToolUsageSummary](#model-toolusagesummary) |
|  |  | `actual_cost_by_provider` | opt | `object` |
|  |  | `actual_total_cost_usd` | opt | `number` (nullable) |
|  |  | `decision_reference_cost_by_provider` | opt | `object` |
|  |  | `embedding` | opt | [EmbeddingToolUsageSummary](#model-embeddingtoolusagesummary) |
|  |  | `embedding_cost` | opt | `number` (default: 0.0) |
|  |  | `llm` | opt | [LlmUsageSummary](#model-llmusagesummary) |
|  |  | `llm_cost` | opt | `number` (default: 0.0) |
|  |  | `reference_cost_by_provider` | opt | `object` |
|  |  | `reference_total_cost_usd` | opt | `number` (default: 0.0) |
|  |  | `rerank_reference_cost_by_provider` | opt | `object` |
|  |  | `search_tool` | opt | [SearchToolUsageSummary](#model-searchtoolusagesummary) |
|  |  | `search_tool_cost` | opt | `number` (default: 0.0) |
|  | `trace` |  | opt | [EvaluationTrace](#model-evaluationtrace) (nullable) |
|  |  | `entrypoint_invocation_ms` | opt | `number` (nullable) |
|  |  | `orchestration_ms` | opt | `number` (nullable) |
|  |  | `scoring_judge_attempt_count` | opt | `integer` (nullable) |
|  |  | `scoring_judge_duration_ms` | opt | `number` (nullable) |
|  |  | `scoring_judge_retry_count` | opt | `integer` (nullable) |
|  |  | `scoring_judge_retry_reasons` | opt | array[`string`] (default: []) |
|  |  | `scoring_judge_selected_routes` | opt | array[`string`] (default: []) |
|  |  | `scoring_judge_status` | opt | `string` (enum: [ok, exhausted, failed]; nullable) |
|  |  | `scoring_ms` | opt | `number` (nullable) |
|  | `uid` |  | req | `integer` |
|  | `usage` |  | req | [UsageModel](#model-usagemodel) |
|  |  | `by_provider` | opt | `object` |
|  |  | `call_count` | req | `integer` |
|  |  | `total_completion_tokens` | req | `integer` |
|  |  | `total_prompt_tokens` | req | `integer` |
|  |  | `total_tokens` | req | `integer` |
|  | `validator_session_id` |  | req | `string` (format: uuid) |
| `server_time` |  |  | req | `string` (format: date-time) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "executions": {
      "default": [],
      "items": {
        "$ref": "#/components/schemas/MinerTaskWorkScoreableExecutionPayload"
      },
      "title": "Executions",
      "type": "array"
    },
    "server_time": {
      "format": "date-time",
      "title": "Server Time",
      "type": "string"
    }
  },
  "required": [
    "server_time"
  ],
  "title": "MinerTaskWorkScoreableExecutionsResponse",
  "type": "object"
}
```

</details>

<a id="model-minertaskworktasksrequest"></a>
### Model: MinerTaskWorkTasksRequest

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `active_attempts` |  |  | opt | array[[MinerTaskAttemptIdentityPayload](#model-minertaskattemptidentitypayload)] (default: []) |
|  | `artifact_id` |  | req | `string` (format: uuid) |
|  | `attempt_number` |  | req | `integer` |
|  | `batch_id` |  | req | `string` (format: uuid) |
|  | `task_id` |  | req | `string` (format: uuid) |
|  | `validator_session_id` |  | opt | `string` (format: uuid; nullable) |
| `max_active_artifacts` |  |  | req | `integer` |
| `owner_generation` |  |  | opt | `integer` (nullable) |
| `target_concurrency` |  |  | req | `integer` |
| `worker_instance_id` |  |  | opt | `string` (format: uuid; nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "active_attempts": {
      "default": [],
      "items": {
        "$ref": "#/components/schemas/MinerTaskAttemptIdentityPayload"
      },
      "title": "Active Attempts",
      "type": "array"
    },
    "max_active_artifacts": {
      "maximum": 256.0,
      "minimum": 1.0,
      "title": "Max Active Artifacts",
      "type": "integer"
    },
    "owner_generation": {
      "anyOf": [
        {
          "minimum": 0.0,
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "title": "Owner Generation"
    },
    "target_concurrency": {
      "maximum": 256.0,
      "minimum": 1.0,
      "title": "Target Concurrency",
      "type": "integer"
    },
    "worker_instance_id": {
      "anyOf": [
        {
          "format": "uuid",
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Worker Instance Id"
    }
  },
  "required": [
    "target_concurrency",
    "max_active_artifacts"
  ],
  "title": "MinerTaskWorkTasksRequest",
  "type": "object"
}
```

</details>

<a id="model-minertaskworktasksresponse"></a>
### Model: MinerTaskWorkTasksResponse

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `owner_generation` |  |  | opt | `integer` (default: 0) |
| `server_time` |  |  | req | `string` (format: date-time) |
| `tasks` |  |  | opt | array[[MinerTaskWorkAssignmentPayload](#model-minertaskworkassignmentpayload)] (default: []) |
|  | `artifact` |  | req | [MinerTaskWorkArtifactPayload](#model-minertaskworkartifactpayload) |
|  |  | `artifact_id` | req | `string` (format: uuid) |
|  |  | `content_hash` | req | `string` |
|  |  | `miner_hotkey_ss58` | opt | `string` (nullable) |
|  |  | `size_bytes` | req | `integer` |
|  |  | `uid` | req | `integer` |
|  | `assignment_token` |  | req | `string` |
|  | `attempt_number` |  | req | `integer` |
|  | `batch_id` |  | req | `string` (format: uuid) |
|  | `input_manifest_grant` |  | opt | `string` (nullable) |
|  | `max_attempts` |  | req | `integer` |
|  | `task` |  | req | [MinerTaskExecutionInput](#model-minertaskexecutioninput) |
|  |  | `budget_usd` | opt | `number` (default: 0.5) |
|  |  | `query` | req | [Query](#model-query) |
|  |  | `task_id` | req | `string` (format: uuid) |
|  |  | `timeout_seconds` | opt | `integer` (default: 300) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "owner_generation": {
      "default": 0,
      "minimum": 0.0,
      "title": "Owner Generation",
      "type": "integer"
    },
    "server_time": {
      "format": "date-time",
      "title": "Server Time",
      "type": "string"
    },
    "tasks": {
      "default": [],
      "items": {
        "$ref": "#/components/schemas/MinerTaskWorkAssignmentPayload"
      },
      "title": "Tasks",
      "type": "array"
    }
  },
  "required": [
    "server_time"
  ],
  "title": "MinerTaskWorkTasksResponse",
  "type": "object"
}
```

</details>

<a id="model-platformtoolproxygrantrequest"></a>
### Model: PlatformToolProxyGrantRequest

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `artifact_id` |  |  | req | `string` (format: uuid) |
| `assignment_token` |  |  | req | `string` |
| `attempt_number` |  |  | req | `integer` |
| `batch_id` |  |  | req | `string` (format: uuid) |
| `task_id` |  |  | req | `string` (format: uuid) |
| `validator_session_id` |  |  | req | `string` (format: uuid) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "artifact_id": {
      "format": "uuid",
      "title": "Artifact Id",
      "type": "string"
    },
    "assignment_token": {
      "minLength": 1,
      "title": "Assignment Token",
      "type": "string"
    },
    "attempt_number": {
      "minimum": 1.0,
      "title": "Attempt Number",
      "type": "integer"
    },
    "batch_id": {
      "format": "uuid",
      "title": "Batch Id",
      "type": "string"
    },
    "task_id": {
      "format": "uuid",
      "title": "Task Id",
      "type": "string"
    },
    "validator_session_id": {
      "format": "uuid",
      "title": "Validator Session Id",
      "type": "string"
    }
  },
  "required": [
    "batch_id",
    "artifact_id",
    "task_id",
    "validator_session_id",
    "attempt_number",
    "assignment_token"
  ],
  "title": "PlatformToolProxyGrantRequest",
  "type": "object"
}
```

</details>

<a id="model-platformtoolproxygrantresponse"></a>
### Model: PlatformToolProxyGrantResponse

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `expires_at` |  |  | req | `string` (format: date-time) |
| `token` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "expires_at": {
      "format": "date-time",
      "title": "Expires At",
      "type": "string"
    },
    "token": {
      "title": "Token",
      "type": "string"
    }
  },
  "required": [
    "token",
    "expires_at"
  ],
  "title": "PlatformToolProxyGrantResponse",
  "type": "object"
}
```

</details>

<a id="model-query"></a>
### Model: Query

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `fast` |  |  | opt | `boolean` (default: False) |
| `output_schema` |  |  | opt | [JsonObject-Input](#model-jsonobject-input) (nullable) |
| `text` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "fast": {
      "default": false,
      "description": "False or omitted selects deep mode (default); true selects correctness-only fast mode.",
      "title": "Fast",
      "type": "boolean"
    },
    "output_schema": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/JsonObject-Input"
        },
        {
          "type": "null"
        }
      ]
    },
    "text": {
      "minLength": 1,
      "title": "Text",
      "type": "string"
    }
  },
  "required": [
    "text"
  ],
  "title": "Query",
  "type": "object"
}
```

</details>

<a id="model-ratingadmissionacceptedresponse"></a>
### Model: RatingAdmissionAcceptedResponse

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `request_id` |  |  | req | `string` (format: uuid) |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "request_id": {
      "format": "uuid",
      "title": "Request Id",
      "type": "string"
    }
  },
  "required": [
    "request_id"
  ],
  "title": "RatingAdmissionAcceptedResponse",
  "type": "object"
}
```

</details>

<a id="model-ratingjudgment"></a>
### Model: RatingJudgment

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `comparison_id` |  |  | req | `string` (format: uuid) |
| `quality_result` |  |  | req | `integer` (enum: [-1, 0, 1]) |
| `two_order_evidence` |  |  | req | [RatingJudgmentRatingQualityEvidence](#model-ratingjudgmentratingqualityevidence) |
|  | `evaluation_trace` |  | opt | [RatingJudgmentEvaluationTrace](#model-ratingjudgmentevaluationtrace) (nullable) |
|  |  | `entrypoint_invocation_ms` | opt | `number` (nullable) |
|  |  | `orchestration_ms` | opt | `number` (nullable) |
|  |  | `scoring_judge_attempt_count` | opt | `integer` (nullable) |
|  |  | `scoring_judge_duration_ms` | opt | `number` (nullable) |
|  |  | `scoring_judge_retry_count` | opt | `integer` (nullable) |
|  |  | `scoring_judge_retry_reasons` | opt | array[`string`] (default: []) |
|  |  | `scoring_judge_selected_routes` | opt | array[`string`] (default: []) |
|  |  | `scoring_judge_status` | opt | `string` (enum: [ok, exhausted, failed]; nullable) |
|  |  | `scoring_ms` | opt | `number` (nullable) |
|  | `first_order_preference` |  | req | `string` (enum: [first, second]) |
|  | `judge_usage` |  | req | [RatingJudgmentJudgeUsageSummary](#model-ratingjudgmentjudgeusagesummary) |
|  |  | `actual_cost_usd` | req | `number` (nullable) |
|  |  | `call_count` | req | `integer` |
|  |  | `completion_tokens` | req | `integer` |
|  |  | `models` | req | array[[RatingJudgmentJudgeModelUsage](#model-ratingjudgmentjudgemodelusage)] |
|  |  | `prompt_tokens` | req | `integer` |
|  |  | `reasoning_tokens` | req | `integer` |
|  |  | `total_tokens` | req | `integer` |
|  | `reasoning` |  | req | [RatingJudgmentScorerReasoning](#model-ratingjudgmentscorerreasoning) (nullable) |
|  |  | `reasoning_tokens` | opt | `integer` (nullable) |
|  |  | `text` | opt | `string` (nullable) |
|  | `second_order_preference` |  | req | `string` (enum: [first, second]) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "comparison_id": {
      "format": "uuid",
      "title": "Comparison Id",
      "type": "string"
    },
    "quality_result": {
      "enum": [
        -1,
        0,
        1
      ],
      "title": "Quality Result",
      "type": "integer"
    },
    "two_order_evidence": {
      "$ref": "#/components/schemas/RatingJudgmentRatingQualityEvidence"
    }
  },
  "required": [
    "comparison_id",
    "quality_result",
    "two_order_evidence"
  ],
  "title": "RatingJudgment",
  "type": "object"
}
```

</details>

<a id="model-ratingjudgmentevaluationtrace"></a>
### Model: RatingJudgmentEvaluationTrace

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `entrypoint_invocation_ms` |  |  | opt | `number` (nullable) |
| `orchestration_ms` |  |  | opt | `number` (nullable) |
| `scoring_judge_attempt_count` |  |  | opt | `integer` (nullable) |
| `scoring_judge_duration_ms` |  |  | opt | `number` (nullable) |
| `scoring_judge_retry_count` |  |  | opt | `integer` (nullable) |
| `scoring_judge_retry_reasons` |  |  | opt | array[`string`] (default: []) |
| `scoring_judge_selected_routes` |  |  | opt | array[`string`] (default: []) |
| `scoring_judge_status` |  |  | opt | `string` (enum: [ok, exhausted, failed]; nullable) |
| `scoring_ms` |  |  | opt | `number` (nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "entrypoint_invocation_ms": {
      "anyOf": [
        {
          "minimum": 0.0,
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Entrypoint Invocation Ms"
    },
    "orchestration_ms": {
      "anyOf": [
        {
          "minimum": 0.0,
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Orchestration Ms"
    },
    "scoring_judge_attempt_count": {
      "anyOf": [
        {
          "minimum": 0,
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Scoring Judge Attempt Count"
    },
    "scoring_judge_duration_ms": {
      "anyOf": [
        {
          "minimum": 0.0,
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Scoring Judge Duration Ms"
    },
    "scoring_judge_retry_count": {
      "anyOf": [
        {
          "minimum": 0,
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Scoring Judge Retry Count"
    },
    "scoring_judge_retry_reasons": {
      "default": [],
      "items": {
        "type": "string"
      },
      "title": "Scoring Judge Retry Reasons",
      "type": "array"
    },
    "scoring_judge_selected_routes": {
      "default": [],
      "items": {
        "type": "string"
      },
      "title": "Scoring Judge Selected Routes",
      "type": "array"
    },
    "scoring_judge_status": {
      "anyOf": [
        {
          "enum": [
            "ok",
            "exhausted",
            "failed"
          ],
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Scoring Judge Status"
    },
    "scoring_ms": {
      "anyOf": [
        {
          "minimum": 0.0,
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Scoring Ms"
    }
  },
  "title": "EvaluationTrace",
  "type": "object"
}
```

</details>

<a id="model-ratingjudgmentjudgemodelusage"></a>
### Model: RatingJudgmentJudgeModelUsage

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `actual_cost_evidence` |  |  | opt | `string` (nullable) |
| `actual_cost_provider` |  |  | opt | `string` (nullable) |
| `actual_cost_source` |  |  | req | `string` (enum: [provider_actual, unavailable]) |
| `actual_cost_usd` |  |  | req | `number` (nullable) |
| `call_count` |  |  | req | `integer` |
| `completion_tokens` |  |  | req | `integer` |
| `model` |  |  | req | `string` |
| `prompt_tokens` |  |  | req | `integer` |
| `provider` |  |  | req | `string` |
| `reasoning_tokens` |  |  | req | `integer` (nullable) |
| `total_tokens` |  |  | req | `integer` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "actual_cost_evidence": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Actual Cost Evidence"
    },
    "actual_cost_provider": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Actual Cost Provider"
    },
    "actual_cost_source": {
      "enum": [
        "provider_actual",
        "unavailable"
      ],
      "title": "Actual Cost Source",
      "type": "string"
    },
    "actual_cost_usd": {
      "anyOf": [
        {
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Actual Cost Usd"
    },
    "call_count": {
      "title": "Call Count",
      "type": "integer"
    },
    "completion_tokens": {
      "title": "Completion Tokens",
      "type": "integer"
    },
    "model": {
      "title": "Model",
      "type": "string"
    },
    "prompt_tokens": {
      "title": "Prompt Tokens",
      "type": "integer"
    },
    "provider": {
      "title": "Provider",
      "type": "string"
    },
    "reasoning_tokens": {
      "anyOf": [
        {
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "title": "Reasoning Tokens"
    },
    "total_tokens": {
      "title": "Total Tokens",
      "type": "integer"
    }
  },
  "required": [
    "provider",
    "model",
    "call_count",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "reasoning_tokens",
    "actual_cost_usd",
    "actual_cost_source"
  ],
  "title": "JudgeModelUsage",
  "type": "object"
}
```

</details>

<a id="model-ratingjudgmentjudgeusagesummary"></a>
### Model: RatingJudgmentJudgeUsageSummary

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `actual_cost_usd` |  |  | req | `number` (nullable) |
| `call_count` |  |  | req | `integer` |
| `completion_tokens` |  |  | req | `integer` |
| `models` |  |  | req | array[[RatingJudgmentJudgeModelUsage](#model-ratingjudgmentjudgemodelusage)] |
|  | `actual_cost_evidence` |  | opt | `string` (nullable) |
|  | `actual_cost_provider` |  | opt | `string` (nullable) |
|  | `actual_cost_source` |  | req | `string` (enum: [provider_actual, unavailable]) |
|  | `actual_cost_usd` |  | req | `number` (nullable) |
|  | `call_count` |  | req | `integer` |
|  | `completion_tokens` |  | req | `integer` |
|  | `model` |  | req | `string` |
|  | `prompt_tokens` |  | req | `integer` |
|  | `provider` |  | req | `string` |
|  | `reasoning_tokens` |  | req | `integer` (nullable) |
|  | `total_tokens` |  | req | `integer` |
| `prompt_tokens` |  |  | req | `integer` |
| `reasoning_tokens` |  |  | req | `integer` |
| `total_tokens` |  |  | req | `integer` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "actual_cost_usd": {
      "anyOf": [
        {
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Actual Cost Usd"
    },
    "call_count": {
      "title": "Call Count",
      "type": "integer"
    },
    "completion_tokens": {
      "title": "Completion Tokens",
      "type": "integer"
    },
    "models": {
      "items": {
        "$ref": "#/components/schemas/RatingJudgmentJudgeModelUsage"
      },
      "title": "Models",
      "type": "array"
    },
    "prompt_tokens": {
      "title": "Prompt Tokens",
      "type": "integer"
    },
    "reasoning_tokens": {
      "title": "Reasoning Tokens",
      "type": "integer"
    },
    "total_tokens": {
      "title": "Total Tokens",
      "type": "integer"
    }
  },
  "required": [
    "call_count",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "reasoning_tokens",
    "actual_cost_usd",
    "models"
  ],
  "title": "JudgeUsageSummary",
  "type": "object"
}
```

</details>

<a id="model-ratingjudgmentratingqualityevidence"></a>
### Model: RatingJudgmentRatingQualityEvidence

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `evaluation_trace` |  |  | opt | [RatingJudgmentEvaluationTrace](#model-ratingjudgmentevaluationtrace) (nullable) |
|  | `entrypoint_invocation_ms` |  | opt | `number` (nullable) |
|  | `orchestration_ms` |  | opt | `number` (nullable) |
|  | `scoring_judge_attempt_count` |  | opt | `integer` (nullable) |
|  | `scoring_judge_duration_ms` |  | opt | `number` (nullable) |
|  | `scoring_judge_retry_count` |  | opt | `integer` (nullable) |
|  | `scoring_judge_retry_reasons` |  | opt | array[`string`] (default: []) |
|  | `scoring_judge_selected_routes` |  | opt | array[`string`] (default: []) |
|  | `scoring_judge_status` |  | opt | `string` (enum: [ok, exhausted, failed]; nullable) |
|  | `scoring_ms` |  | opt | `number` (nullable) |
| `first_order_preference` |  |  | req | `string` (enum: [first, second]) |
| `judge_usage` |  |  | req | [RatingJudgmentJudgeUsageSummary](#model-ratingjudgmentjudgeusagesummary) |
|  | `actual_cost_usd` |  | req | `number` (nullable) |
|  | `call_count` |  | req | `integer` |
|  | `completion_tokens` |  | req | `integer` |
|  | `models` |  | req | array[[RatingJudgmentJudgeModelUsage](#model-ratingjudgmentjudgemodelusage)] |
|  |  | `actual_cost_evidence` | opt | `string` (nullable) |
|  |  | `actual_cost_provider` | opt | `string` (nullable) |
|  |  | `actual_cost_source` | req | `string` (enum: [provider_actual, unavailable]) |
|  |  | `actual_cost_usd` | req | `number` (nullable) |
|  |  | `call_count` | req | `integer` |
|  |  | `completion_tokens` | req | `integer` |
|  |  | `model` | req | `string` |
|  |  | `prompt_tokens` | req | `integer` |
|  |  | `provider` | req | `string` |
|  |  | `reasoning_tokens` | req | `integer` (nullable) |
|  |  | `total_tokens` | req | `integer` |
|  | `prompt_tokens` |  | req | `integer` |
|  | `reasoning_tokens` |  | req | `integer` |
|  | `total_tokens` |  | req | `integer` |
| `reasoning` |  |  | req | [RatingJudgmentScorerReasoning](#model-ratingjudgmentscorerreasoning) (nullable) |
|  | `reasoning_tokens` |  | opt | `integer` (nullable) |
|  | `text` |  | opt | `string` (nullable) |
| `second_order_preference` |  |  | req | `string` (enum: [first, second]) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "evaluation_trace": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/RatingJudgmentEvaluationTrace"
        },
        {
          "type": "null"
        }
      ],
      "default": null
    },
    "first_order_preference": {
      "enum": [
        "first",
        "second"
      ],
      "title": "First Order Preference",
      "type": "string"
    },
    "judge_usage": {
      "$ref": "#/components/schemas/RatingJudgmentJudgeUsageSummary"
    },
    "reasoning": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/RatingJudgmentScorerReasoning"
        },
        {
          "type": "null"
        }
      ]
    },
    "second_order_preference": {
      "enum": [
        "first",
        "second"
      ],
      "title": "Second Order Preference",
      "type": "string"
    }
  },
  "required": [
    "first_order_preference",
    "second_order_preference",
    "reasoning",
    "judge_usage"
  ],
  "title": "RatingQualityEvidence",
  "type": "object"
}
```

</details>

<a id="model-ratingjudgmentscorerreasoning"></a>
### Model: RatingJudgmentScorerReasoning

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `reasoning_tokens` |  |  | opt | `integer` (nullable) |
| `text` |  |  | opt | `string` (nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "reasoning_tokens": {
      "anyOf": [
        {
          "minimum": 0,
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Reasoning Tokens"
    },
    "text": {
      "anyOf": [
        {
          "minLength": 1,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Text"
    }
  },
  "title": "ScorerReasoning",
  "type": "object"
}
```

</details>

<a id="model-ratingwork"></a>
### Model: RatingWork

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `comparison_id` |  |  | req | `string` (format: uuid) |
| `first` |  |  | req | [EndpointAnswer](#model-endpointanswer) |
|  | `assignment_id` |  | req | `string` (format: uuid) |
|  | `callback_body_utf8` |  | req | `string` |
|  | `expected_hotkey` |  | req | `string` |
|  | `receipt_logs` |  | req | array[[EndpointReceipt](#model-endpointreceipt)] |
|  |  | `assignment_id` | req | `string` (format: uuid) |
|  |  | `issued_at` | req | `string` (format: date-time) |
|  |  | `receipt_id` | req | `string` |
|  |  | `results` | req | array[[SearchToolResult](#model-searchtoolresult)] |
|  |  | `tool` | req | `string` (enum: [search_web, search_ai, fetch_page, embed_text, rerank, decision_query, llm_chat, test_tool, tooling_info]) |
|  | `signature_hex` |  | req | `string` |
|  | `signed_callback_path` |  | req | `string` |
| `query` |  |  | req | [Query](#model-query) |
|  | `fast` |  | opt | `boolean` (default: False) |
|  | `output_schema` |  | opt | [JsonObject-Input](#model-jsonobject-input) (nullable) |
|  | `text` |  | req | `string` |
| `second` |  |  | req | [EndpointAnswer](#model-endpointanswer) |
|  | `assignment_id` |  | req | `string` (format: uuid) |
|  | `callback_body_utf8` |  | req | `string` |
|  | `expected_hotkey` |  | req | `string` |
|  | `receipt_logs` |  | req | array[[EndpointReceipt](#model-endpointreceipt)] |
|  |  | `assignment_id` | req | `string` (format: uuid) |
|  |  | `issued_at` | req | `string` (format: date-time) |
|  |  | `receipt_id` | req | `string` |
|  |  | `results` | req | array[[SearchToolResult](#model-searchtoolresult)] |
|  |  | `tool` | req | `string` (enum: [search_web, search_ai, fetch_page, embed_text, rerank, decision_query, llm_chat, test_tool, tooling_info]) |
|  | `signature_hex` |  | req | `string` |
|  | `signed_callback_path` |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "comparison_id": {
      "format": "uuid",
      "title": "Comparison Id",
      "type": "string"
    },
    "first": {
      "$ref": "#/components/schemas/EndpointAnswer"
    },
    "query": {
      "$ref": "#/components/schemas/Query"
    },
    "second": {
      "$ref": "#/components/schemas/EndpointAnswer"
    }
  },
  "required": [
    "comparison_id",
    "query",
    "first",
    "second"
  ],
  "title": "RatingWork",
  "type": "object"
}
```

</details>

<a id="model-ratingworkpage"></a>
### Model: RatingWorkPage

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `items` |  |  | req | array[[RatingWork](#model-ratingwork)] |
|  | `comparison_id` |  | req | `string` (format: uuid) |
|  | `first` |  | req | [EndpointAnswer](#model-endpointanswer) |
|  |  | `assignment_id` | req | `string` (format: uuid) |
|  |  | `callback_body_utf8` | req | `string` |
|  |  | `expected_hotkey` | req | `string` |
|  |  | `receipt_logs` | req | array[[EndpointReceipt](#model-endpointreceipt)] |
|  |  | `signature_hex` | req | `string` |
|  |  | `signed_callback_path` | req | `string` |
|  | `query` |  | req | [Query](#model-query) |
|  |  | `fast` | opt | `boolean` (default: False) |
|  |  | `output_schema` | opt | [JsonObject-Input](#model-jsonobject-input) (nullable) |
|  |  | `text` | req | `string` |
|  | `second` |  | req | [EndpointAnswer](#model-endpointanswer) |
|  |  | `assignment_id` | req | `string` (format: uuid) |
|  |  | `callback_body_utf8` | req | `string` |
|  |  | `expected_hotkey` | req | `string` |
|  |  | `receipt_logs` | req | array[[EndpointReceipt](#model-endpointreceipt)] |
|  |  | `signature_hex` | req | `string` |
|  |  | `signed_callback_path` | req | `string` |
| `next_after` |  |  | opt | `string` (format: uuid; nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "items": {
      "items": {
        "$ref": "#/components/schemas/RatingWork"
      },
      "title": "Items",
      "type": "array"
    },
    "next_after": {
      "anyOf": [
        {
          "format": "uuid",
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Next After"
    }
  },
  "required": [
    "items"
  ],
  "title": "RatingWorkPage",
  "type": "object"
}
```

</details>

<a id="model-referenceanswer"></a>
### Model: ReferenceAnswer

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `citations` |  |  | opt | array[[AnswerCitation](#model-answercitation) (nullable)] (nullable) |
|  | `excerpts` |  | opt | array[[CitationExcerpt](#model-citationexcerpt)] (default: []) |
|  |  | `end` | opt | `integer` (nullable) |
|  |  | `start` | opt | `integer` (nullable) |
|  |  | `text` | req | `string` |
|  | `title` |  | opt | `string` (nullable) |
|  | `url` |  | req | `string` |
| `note` |  |  | opt | `string` (nullable) |
| `rubric` |  |  | opt | [ReferenceAnswerRubric](#model-referenceanswerrubric) (nullable) |
|  | `answer_components` |  | opt | array[`string`] (default: []) |
|  | `projection_spec` |  | opt | [StructuredOutputProjectionSpec](#model-structuredoutputprojectionspec) (nullable) |
|  |  | `context_paths` | opt | array[`string`] (default: []) |
|  |  | `local_id_joins` | opt | array[[LocalIdJoinSpec](#model-localidjoinspec)] (default: []) |
|  |  | `rationale` | opt | `string` (default: ) |
|  |  | `target_paths` | opt | array[`string`] (default: []) |
|  |  | `version` | opt | `string` (default: v1) |
|  | `scope` |  | opt | `string` (nullable) |
| `text` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "citations": {
      "anyOf": [
        {
          "items": {
            "anyOf": [
              {
                "$ref": "#/components/schemas/AnswerCitation"
              },
              {
                "type": "null"
              }
            ]
          },
          "type": "array"
        },
        {
          "type": "null"
        }
      ],
      "description": "Hydrated submitted citation positions in order. Miners submit only non-null CitationRef entries. An AnswerCitation means that the submitted position resolved to authoritative public evidence; null means that the submitted position could not be resolved or hydrated. A null provides no factual support, and submitted positions are never deleted, renumbered, or remapped.",
      "title": "Citations"
    },
    "note": {
      "anyOf": [
        {
          "maxLength": 80000,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "description": "Optional public supplementary content that may explain, qualify, support, or correct the required answer. It cannot replace or repair a missing or invalid answer. Factual claims use the same citations array.",
      "title": "Note"
    },
    "rubric": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/ReferenceAnswerRubric"
        },
        {
          "type": "null"
        }
      ]
    },
    "text": {
      "minLength": 1,
      "title": "Text",
      "type": "string"
    }
  },
  "required": [
    "text"
  ],
  "title": "ReferenceAnswer",
  "type": "object"
}
```

</details>

<a id="model-referenceanswerrubric"></a>
### Model: ReferenceAnswerRubric

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `answer_components` |  |  | opt | array[`string`] (default: []) |
| `projection_spec` |  |  | opt | [StructuredOutputProjectionSpec](#model-structuredoutputprojectionspec) (nullable) |
|  | `context_paths` |  | opt | array[`string`] (default: []) |
|  | `local_id_joins` |  | opt | array[[LocalIdJoinSpec](#model-localidjoinspec)] (default: []) |
|  |  | `context_fields` | opt | array[`string`] (default: []) |
|  |  | `label` | opt | `string` (nullable) |
|  |  | `lookup_collection_path` | req | `string` |
|  |  | `lookup_extract_fields` | req | array[`string`] |
|  |  | `lookup_id_field` | opt | `string` (nullable) |
|  |  | `source_id_path` | req | `string` |
|  | `rationale` |  | opt | `string` (default: ) |
|  | `target_paths` |  | opt | array[`string`] (default: []) |
|  | `version` |  | opt | `string` (default: v1) |
| `scope` |  |  | opt | `string` (nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "description": "Authoritative F1 grading rubric; never exposed to pairwise judges or public monitoring.",
  "properties": {
    "answer_components": {
      "default": [],
      "items": {
        "type": "string"
      },
      "title": "Answer Components",
      "type": "array"
    },
    "projection_spec": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/StructuredOutputProjectionSpec"
        },
        {
          "type": "null"
        }
      ]
    },
    "scope": {
      "anyOf": [
        {
          "maxLength": 80000,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Scope"
    }
  },
  "title": "ReferenceAnswerRubric",
  "type": "object"
}
```

</details>

<a id="model-registerminerrequest"></a>
### Model: RegisterMinerRequest

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `block_at_registration` |  |  | opt | `integer` (nullable) |
| `nonce` |  |  | req | `string` |
| `timestamp` |  |  | req | `string` (format: date-time) |
| `url` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "block_at_registration": {
      "anyOf": [
        {
          "minimum": 0.0,
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "deprecated": true,
      "description": "Ignored compatibility field. Platform derives the registration block from finalized membership.",
      "title": "Block At Registration"
    },
    "nonce": {
      "pattern": "^[0-9a-f]{64}$",
      "title": "Nonce",
      "type": "string"
    },
    "timestamp": {
      "format": "date-time",
      "title": "Timestamp",
      "type": "string"
    },
    "url": {
      "maxLength": 2000,
      "minLength": 1,
      "title": "Url",
      "type": "string"
    }
  },
  "required": [
    "url",
    "timestamp",
    "nonce"
  ],
  "title": "RegisterMinerRequest",
  "type": "object"
}
```

</details>

<a id="model-registerminerresponse"></a>
### Model: RegisterMinerResponse

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `miner_id` |  |  | req | `string` (format: uuid) |
| `miner_registration_id` |  |  | req | `string` (format: uuid) |
| `url` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "miner_id": {
      "format": "uuid",
      "title": "Miner Id",
      "type": "string"
    },
    "miner_registration_id": {
      "format": "uuid",
      "title": "Miner Registration Id",
      "type": "string"
    },
    "url": {
      "title": "Url",
      "type": "string"
    }
  },
  "required": [
    "miner_id",
    "miner_registration_id",
    "url"
  ],
  "title": "RegisterMinerResponse",
  "type": "object"
}
```

</details>

<a id="model-registervalidatorrequest"></a>
### Model: RegisterValidatorRequest

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `base_url` |  |  | req | `string` |
| `cgroup_probe` |  |  | opt | [CgroupProbeReport](#model-cgroupprobereport) (nullable) |
|  | `active_mode` |  | req | `string` (enum: [isolated, flat_fallback]) |
|  | `cgroup_driver` |  | opt | `string` (nullable) |
|  | `cgroup_version` |  | opt | `string` (nullable) |
|  | `checked_at` |  | req | `string` (format: date-time) |
|  | `cleanup` |  | req | `string` (enum: [succeeded, not_needed, unconfirmed]) |
|  | `cleanup_details` |  | opt | `string` (default: ) |
|  | `details` |  | opt | `string` (default: ) |
|  | `docker_api_version` |  | opt | `string` (nullable) |
|  | `docker_engine_version` |  | opt | `string` (nullable) |
|  | `isolation_label` |  | opt | `string` (nullable) |
|  | `probe_id` |  | req | `string` (format: uuid) |
|  | `query_memory_limits_mib` |  | req | array[`integer`] |
|  | `sandbox_image_id` |  | opt | `string` (nullable) |
|  | `stage` |  | req | `string` |
|  | `status` |  | req | `string` (enum: [succeeded, failed, skipped]) |
| `local_image_id` |  |  | opt | `string` (nullable) |
| `registry_digest` |  |  | opt | `string` (nullable) |
| `source_revision` |  |  | opt | `string` (nullable) |
| `storage_probe` |  |  | opt | [StorageProbeReport](#model-storageprobereport) (nullable) |
|  | `bytes_per_second` |  | req | `integer` |
|  | `checked_at` |  | req | `string` (format: date-time) |
|  | `cleanup` |  | req | `string` (enum: [succeeded, not_needed, unconfirmed]) |
|  | `cleanup_details` |  | opt | `string` (default: ) |
|  | `details` |  | opt | `string` (default: ) |
|  | `docker_api_version` |  | opt | `string` (nullable) |
|  | `docker_engine_version` |  | opt | `string` (nullable) |
|  | `image_bytes` |  | req | `integer` |
|  | `iops` |  | req | `integer` |
|  | `probe_id` |  | req | `string` (format: uuid) |
|  | `stage` |  | req | `string` |
|  | `status` |  | req | `string` (enum: [succeeded, failed]) |
| `validator_version` |  |  | opt | `string` (nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "base_url": {
      "minLength": 1,
      "title": "Base Url",
      "type": "string"
    },
    "cgroup_probe": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/CgroupProbeReport"
        },
        {
          "type": "null"
        }
      ]
    },
    "local_image_id": {
      "anyOf": [
        {
          "minLength": 1,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Local Image Id"
    },
    "registry_digest": {
      "anyOf": [
        {
          "minLength": 1,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Registry Digest"
    },
    "source_revision": {
      "anyOf": [
        {
          "minLength": 1,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Source Revision"
    },
    "storage_probe": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/StorageProbeReport"
        },
        {
          "type": "null"
        }
      ]
    },
    "validator_version": {
      "anyOf": [
        {
          "minLength": 1,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Validator Version"
    }
  },
  "required": [
    "base_url"
  ],
  "title": "RegisterValidatorRequest",
  "type": "object"
}
```

</details>

<a id="model-reposearchensureindexrequestmodel"></a>
### Model: RepoSearchEnsureIndexRequestModel

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `commit_sha` |  |  | req | `string` |
| `repo_url` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "commit_sha": {
      "pattern": "^[0-9a-f]{40}$",
      "title": "Commit Sha",
      "type": "string"
    },
    "repo_url": {
      "title": "Repo Url",
      "type": "string"
    }
  },
  "required": [
    "repo_url",
    "commit_sha"
  ],
  "title": "RepoSearchEnsureIndexRequestModel",
  "type": "object"
}
```

</details>

<a id="model-response"></a>
### Model: Response

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `citations` |  |  | opt | array[[AnswerCitation](#model-answercitation) (nullable)] (nullable) |
|  | `excerpts` |  | opt | array[[CitationExcerpt](#model-citationexcerpt)] (default: []) |
|  |  | `end` | opt | `integer` (nullable) |
|  |  | `start` | opt | `integer` (nullable) |
|  |  | `text` | req | `string` |
|  | `title` |  | opt | `string` (nullable) |
|  | `url` |  | req | `string` |
| `note` |  |  | opt | `string` (nullable) |
| `output` |  |  | opt | [JsonValue-Input](#model-jsonvalue-input) (nullable) |
| `text` |  |  | opt | `string` (nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "citations": {
      "anyOf": [
        {
          "items": {
            "anyOf": [
              {
                "$ref": "#/components/schemas/AnswerCitation"
              },
              {
                "type": "null"
              }
            ]
          },
          "type": "array"
        },
        {
          "type": "null"
        }
      ],
      "description": "Hydrated submitted citation positions in order. Miners submit only non-null CitationRef entries. An AnswerCitation means that the submitted position resolved to authoritative public evidence; null means that the submitted position could not be resolved or hydrated. A null provides no factual support, and submitted positions are never deleted, renumbered, or remapped.",
      "title": "Citations"
    },
    "note": {
      "anyOf": [
        {
          "maxLength": 80000,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "description": "Optional public supplementary content that may explain, qualify, support, or correct the required answer. It cannot replace or repair a missing or invalid answer. Factual claims use the same citations array.",
      "title": "Note"
    },
    "output": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/JsonValue-Input"
        },
        {
          "type": "null"
        }
      ]
    },
    "text": {
      "anyOf": [
        {
          "maxLength": 80000,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Text"
    }
  },
  "title": "Response",
  "type": "object"
}
```

</details>

<a id="model-sandboxfailurediagnostics"></a>
### Model: SandboxFailureDiagnostics

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `container_id` |  |  | opt | `string` (nullable) |
| `container_name` |  |  | opt | `string` (nullable) |
| `docker_inspect_error_tail` |  |  | opt | `string` (nullable) |
| `docker_logs_error_tail` |  |  | opt | `string` (nullable) |
| `docker_logs_tail` |  |  | opt | `string` (nullable) |
| `error_text` |  |  | opt | `string` (nullable) |
| `exit_code` |  |  | opt | `integer` (nullable) |
| `image` |  |  | opt | `string` (nullable) |
| `oom_killed` |  |  | opt | `boolean` (nullable) |
| `pull_policy` |  |  | opt | `string` (nullable) |
| `pull_returncode` |  |  | opt | `integer` (nullable) |
| `pull_stderr_tail` |  |  | opt | `string` (nullable) |
| `pull_stdout_tail` |  |  | opt | `string` (nullable) |
| `run_returncode` |  |  | opt | `integer` (nullable) |
| `run_stderr_tail` |  |  | opt | `string` (nullable) |
| `run_stdout_tail` |  |  | opt | `string` (nullable) |
| `state_error` |  |  | opt | `string` (nullable) |
| `status` |  |  | opt | `string` (nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "container_id": {
      "anyOf": [
        {
          "maxLength": 512,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Container Id"
    },
    "container_name": {
      "anyOf": [
        {
          "maxLength": 512,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Container Name"
    },
    "docker_inspect_error_tail": {
      "anyOf": [
        {
          "maxLength": 4096,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Docker Inspect Error Tail"
    },
    "docker_logs_error_tail": {
      "anyOf": [
        {
          "maxLength": 4096,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Docker Logs Error Tail"
    },
    "docker_logs_tail": {
      "anyOf": [
        {
          "maxLength": 8192,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Docker Logs Tail"
    },
    "error_text": {
      "anyOf": [
        {
          "maxLength": 4096,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Error Text"
    },
    "exit_code": {
      "anyOf": [
        {
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "title": "Exit Code"
    },
    "image": {
      "anyOf": [
        {
          "maxLength": 512,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Image"
    },
    "oom_killed": {
      "anyOf": [
        {
          "type": "boolean"
        },
        {
          "type": "null"
        }
      ],
      "title": "Oom Killed"
    },
    "pull_policy": {
      "anyOf": [
        {
          "maxLength": 512,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Pull Policy"
    },
    "pull_returncode": {
      "anyOf": [
        {
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "title": "Pull Returncode"
    },
    "pull_stderr_tail": {
      "anyOf": [
        {
          "maxLength": 4096,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Pull Stderr Tail"
    },
    "pull_stdout_tail": {
      "anyOf": [
        {
          "maxLength": 4096,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Pull Stdout Tail"
    },
    "run_returncode": {
      "anyOf": [
        {
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "title": "Run Returncode"
    },
    "run_stderr_tail": {
      "anyOf": [
        {
          "maxLength": 4096,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Run Stderr Tail"
    },
    "run_stdout_tail": {
      "anyOf": [
        {
          "maxLength": 4096,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Run Stdout Tail"
    },
    "state_error": {
      "anyOf": [
        {
          "maxLength": 2048,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "State Error"
    },
    "status": {
      "anyOf": [
        {
          "maxLength": 512,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Status"
    }
  },
  "title": "SandboxFailureDiagnostics",
  "type": "object"
}
```

</details>

<a id="model-scorebreakdown"></a>
### Model: ScoreBreakdown

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `comparison_score` |  |  | req | `number` |
| `f1_score` |  |  | opt | `number` (nullable) |
| `f1_score_evidence` |  |  | opt | [FastScoreEvidence](#model-fastscoreevidence) (nullable) |
|  | `excessive_components` |  | req | array[[FastScoreExcessiveComponent](#model-fastscoreexcessivecomponent)] |
|  |  | `component_id` | req | `string` |
|  | `expected_components` |  | req | array[[FastScoreExpectedComponent](#model-fastscoreexpectedcomponent)] |
|  |  | `component_id` | req | `string` |
|  |  | `is_correct` | req | `boolean` |
|  | `precision` |  | req | `number` |
|  | `recall` |  | req | `number` |
| `fast_score_evidence` |  |  | opt | [FastScoreEvidence](#model-fastscoreevidence) (nullable) |
|  | `excessive_components` |  | req | array[[FastScoreExcessiveComponent](#model-fastscoreexcessivecomponent)] |
|  |  | `component_id` | req | `string` |
|  | `expected_components` |  | req | array[[FastScoreExpectedComponent](#model-fastscoreexpectedcomponent)] |
|  |  | `component_id` | req | `string` |
|  |  | `is_correct` | req | `boolean` |
|  | `precision` |  | req | `number` |
|  | `recall` |  | req | `number` |
| `reasoning` |  |  | opt | [ScorerReasoning](#model-scorerreasoning) (nullable) |
|  | `reasoning_tokens` |  | opt | `integer` (nullable) |
|  | `text` |  | opt | `string` (nullable) |
| `scoring_version` |  |  | req | `string` |
| `total_score` |  |  | req | `number` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "comparison_score": {
      "maximum": 1.0,
      "minimum": 0.0,
      "title": "Comparison Score",
      "type": "number"
    },
    "f1_score": {
      "anyOf": [
        {
          "maximum": 1.0,
          "minimum": 0.0,
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "F1 Score"
    },
    "f1_score_evidence": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/FastScoreEvidence"
        },
        {
          "type": "null"
        }
      ]
    },
    "fast_score_evidence": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/FastScoreEvidence"
        },
        {
          "type": "null"
        }
      ]
    },
    "reasoning": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/ScorerReasoning"
        },
        {
          "type": "null"
        }
      ]
    },
    "scoring_version": {
      "minLength": 1,
      "title": "Scoring Version",
      "type": "string"
    },
    "total_score": {
      "maximum": 1.0,
      "minimum": 0.0,
      "title": "Total Score",
      "type": "number"
    }
  },
  "required": [
    "comparison_score",
    "total_score",
    "scoring_version"
  ],
  "title": "ScoreBreakdown",
  "type": "object"
}
```

</details>

<a id="model-scorerreasoning"></a>
### Model: ScorerReasoning

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `reasoning_tokens` |  |  | opt | `integer` (nullable) |
| `text` |  |  | opt | `string` (nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "reasoning_tokens": {
      "anyOf": [
        {
          "minimum": 0.0,
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "title": "Reasoning Tokens"
    },
    "text": {
      "anyOf": [
        {
          "minLength": 1,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Text"
    }
  },
  "title": "ScorerReasoning",
  "type": "object"
}
```

</details>

<a id="model-scriptartifactmodel"></a>
### Model: ScriptArtifactModel

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `artifact_id` |  |  | req | `string` (format: uuid) |
| `content_hash` |  |  | req | `string` |
| `size_bytes` |  |  | req | `integer` |
| `submitted_at` |  |  | req | `string` (format: date-time) |
| `uid` |  |  | req | `integer` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "artifact_id": {
      "format": "uuid",
      "title": "Artifact Id",
      "type": "string"
    },
    "content_hash": {
      "title": "Content Hash",
      "type": "string"
    },
    "size_bytes": {
      "title": "Size Bytes",
      "type": "integer"
    },
    "submitted_at": {
      "format": "date-time",
      "title": "Submitted At",
      "type": "string"
    },
    "uid": {
      "title": "Uid",
      "type": "integer"
    }
  },
  "required": [
    "uid",
    "artifact_id",
    "content_hash",
    "size_bytes",
    "submitted_at"
  ],
  "title": "ScriptArtifactModel",
  "type": "object"
}
```

</details>

<a id="model-searchreporesult"></a>
### Model: SearchRepoResult

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `bm25` |  |  | opt | `number` (nullable) |
| `excerpt` |  |  | opt | `string` (nullable) |
| `path` |  |  | req | `string` |
| `title` |  |  | opt | `string` (nullable) |
| `url` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "description": "Single repository search result item.",
  "properties": {
    "bm25": {
      "anyOf": [
        {
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Bm25"
    },
    "excerpt": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Excerpt"
    },
    "path": {
      "title": "Path",
      "type": "string"
    },
    "title": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Title"
    },
    "url": {
      "title": "Url",
      "type": "string"
    }
  },
  "required": [
    "path",
    "url"
  ],
  "title": "SearchRepoResult",
  "type": "object"
}
```

</details>

<a id="model-searchreposearchrequest"></a>
### Model: SearchRepoSearchRequest

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `commit_sha` |  |  | req | `string` |
| `limit` |  |  | opt | `integer` (default: 10) |
| `path_glob` |  |  | opt | `string` (nullable) |
| `query` |  |  | req | `string` |
| `repo_url` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "description": "Query parameters for the platform repo-search callback.",
  "properties": {
    "commit_sha": {
      "pattern": "^[0-9a-f]{40}$",
      "title": "Commit Sha",
      "type": "string"
    },
    "limit": {
      "default": 10,
      "maximum": 50.0,
      "minimum": 1.0,
      "title": "Limit",
      "type": "integer"
    },
    "path_glob": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Path Glob"
    },
    "query": {
      "title": "Query",
      "type": "string"
    },
    "repo_url": {
      "title": "Repo Url",
      "type": "string"
    }
  },
  "required": [
    "repo_url",
    "commit_sha",
    "query"
  ],
  "title": "SearchRepoSearchRequest",
  "type": "object"
}
```

</details>

<a id="model-searchreposearchresponse"></a>
### Model: SearchRepoSearchResponse

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `data` |  |  | opt | array[[SearchRepoResult](#model-searchreporesult)] |
|  | `bm25` |  | opt | `number` (nullable) |
|  | `excerpt` |  | opt | `string` (nullable) |
|  | `path` |  | req | `string` |
|  | `title` |  | opt | `string` (nullable) |
|  | `url` |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "description": "Response payload for the platform repo-search callback.",
  "properties": {
    "data": {
      "items": {
        "$ref": "#/components/schemas/SearchRepoResult"
      },
      "title": "Data",
      "type": "array"
    }
  },
  "title": "SearchRepoSearchResponse",
  "type": "object"
}
```

</details>

<a id="model-searchtoolresult"></a>
### Model: SearchToolResult

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `index` |  |  | req | `integer` |
| `note` |  |  | opt | `string` (nullable) |
| `raw` |  |  | opt | [JsonValue-Output](#model-jsonvalue-output) (nullable) |
| `result_id` |  |  | req | `string` |
| `title` |  |  | opt | `string` (nullable) |
| `url` |  |  | opt | `string` (default: ) |

<details>
<summary>JSON schema</summary>

```json
{
  "description": "Normalized search result that miners may cite.",
  "properties": {
    "index": {
      "title": "Index",
      "type": "integer"
    },
    "note": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Note"
    },
    "raw": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/JsonValue-Output"
        },
        {
          "type": "null"
        }
      ]
    },
    "result_id": {
      "title": "Result Id",
      "type": "string"
    },
    "title": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Title"
    },
    "url": {
      "default": "",
      "title": "Url",
      "type": "string"
    }
  },
  "required": [
    "index",
    "result_id"
  ],
  "title": "SearchToolResult",
  "type": "object"
}
```

</details>

<a id="model-searchtoolusagesummary"></a>
### Model: SearchToolUsageSummary

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `actual_cost` |  |  | opt | `number` (nullable) |
| `call_count` |  |  | opt | `integer` (default: 0) |
| `cost` |  |  | opt | `number` (default: 0.0) |
| `reference_cost` |  |  | opt | `number` (default: 0.0) |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "actual_cost": {
      "anyOf": [
        {
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Actual Cost"
    },
    "call_count": {
      "default": 0,
      "title": "Call Count",
      "type": "integer"
    },
    "cost": {
      "default": 0.0,
      "title": "Cost",
      "type": "number"
    },
    "reference_cost": {
      "default": 0.0,
      "title": "Reference Cost",
      "type": "number"
    }
  },
  "title": "SearchToolUsageSummary",
  "type": "object"
}
```

</details>

<a id="model-sessionmodel"></a>
### Model: SessionModel

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `expires_at` |  |  | req | `string` |
| `issued_at` |  |  | req | `string` |
| `session_id` |  |  | req | `string` (format: uuid) |
| `status` |  |  | req | `string` |
| `uid` |  |  | req | `integer` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "expires_at": {
      "minLength": 1,
      "title": "Expires At",
      "type": "string"
    },
    "issued_at": {
      "minLength": 1,
      "title": "Issued At",
      "type": "string"
    },
    "session_id": {
      "format": "uuid",
      "title": "Session Id",
      "type": "string"
    },
    "status": {
      "minLength": 1,
      "title": "Status",
      "type": "string"
    },
    "uid": {
      "minimum": 0.0,
      "title": "Uid",
      "type": "integer"
    }
  },
  "required": [
    "session_id",
    "uid",
    "status",
    "issued_at",
    "expires_at"
  ],
  "title": "SessionModel",
  "type": "object"
}
```

</details>

<a id="model-spanmodel"></a>
### Model: SpanModel

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `end` |  |  | req | `integer` |
| `excerpt` |  |  | req | `string` |
| `start` |  |  | req | `integer` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "end": {
      "title": "End",
      "type": "integer"
    },
    "excerpt": {
      "title": "Excerpt",
      "type": "string"
    },
    "start": {
      "title": "Start",
      "type": "integer"
    }
  },
  "required": [
    "excerpt",
    "start",
    "end"
  ],
  "title": "SpanModel",
  "type": "object"
}
```

</details>

<a id="model-statusresponse"></a>
### Model: StatusResponse

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `status` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "status": {
      "title": "Status",
      "type": "string"
    }
  },
  "required": [
    "status"
  ],
  "title": "StatusResponse",
  "type": "object"
}
```

</details>

<a id="model-storageprobereport"></a>
### Model: StorageProbeReport

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `bytes_per_second` |  |  | req | `integer` |
| `checked_at` |  |  | req | `string` (format: date-time) |
| `cleanup` |  |  | req | `string` (enum: [succeeded, not_needed, unconfirmed]) |
| `cleanup_details` |  |  | opt | `string` (default: ) |
| `details` |  |  | opt | `string` (default: ) |
| `docker_api_version` |  |  | opt | `string` (nullable) |
| `docker_engine_version` |  |  | opt | `string` (nullable) |
| `image_bytes` |  |  | req | `integer` |
| `iops` |  |  | req | `integer` |
| `probe_id` |  |  | req | `string` (format: uuid) |
| `stage` |  |  | req | `string` |
| `status` |  |  | req | `string` (enum: [succeeded, failed]) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "properties": {
    "bytes_per_second": {
      "exclusiveMinimum": 0.0,
      "title": "Bytes Per Second",
      "type": "integer"
    },
    "checked_at": {
      "format": "date-time",
      "title": "Checked At",
      "type": "string"
    },
    "cleanup": {
      "enum": [
        "succeeded",
        "not_needed",
        "unconfirmed"
      ],
      "title": "Cleanup",
      "type": "string"
    },
    "cleanup_details": {
      "default": "",
      "maxLength": 12000,
      "title": "Cleanup Details",
      "type": "string"
    },
    "details": {
      "default": "",
      "maxLength": 12000,
      "title": "Details",
      "type": "string"
    },
    "docker_api_version": {
      "anyOf": [
        {
          "maxLength": 128,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Docker Api Version"
    },
    "docker_engine_version": {
      "anyOf": [
        {
          "maxLength": 128,
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Docker Engine Version"
    },
    "image_bytes": {
      "exclusiveMinimum": 0.0,
      "title": "Image Bytes",
      "type": "integer"
    },
    "iops": {
      "exclusiveMinimum": 0.0,
      "title": "Iops",
      "type": "integer"
    },
    "probe_id": {
      "format": "uuid",
      "title": "Probe Id",
      "type": "string"
    },
    "stage": {
      "maxLength": 160,
      "title": "Stage",
      "type": "string"
    },
    "status": {
      "enum": [
        "succeeded",
        "failed"
      ],
      "title": "Status",
      "type": "string"
    }
  },
  "required": [
    "probe_id",
    "checked_at",
    "status",
    "stage",
    "cleanup",
    "image_bytes",
    "iops",
    "bytes_per_second"
  ],
  "title": "StorageProbeReport",
  "type": "object"
}
```

</details>

<a id="model-structuredoutputprojectionspec"></a>
### Model: StructuredOutputProjectionSpec

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `context_paths` |  |  | opt | array[`string`] (default: []) |
| `local_id_joins` |  |  | opt | array[[LocalIdJoinSpec](#model-localidjoinspec)] (default: []) |
|  | `context_fields` |  | opt | array[`string`] (default: []) |
|  | `label` |  | opt | `string` (nullable) |
|  | `lookup_collection_path` |  | req | `string` |
|  | `lookup_extract_fields` |  | req | array[`string`] |
|  | `lookup_id_field` |  | opt | `string` (nullable) |
|  | `source_id_path` |  | req | `string` |
| `rationale` |  |  | opt | `string` (default: ) |
| `target_paths` |  |  | opt | array[`string`] (default: []) |
| `version` |  |  | opt | `string` (default: v1) |

<details>
<summary>JSON schema</summary>

```json
{
  "additionalProperties": false,
  "description": "Versioned declarative projection spec linking rubric components to an output schema.",
  "properties": {
    "context_paths": {
      "default": [],
      "items": {
        "type": "string"
      },
      "title": "Context Paths",
      "type": "array"
    },
    "local_id_joins": {
      "default": [],
      "items": {
        "$ref": "#/components/schemas/LocalIdJoinSpec"
      },
      "title": "Local Id Joins",
      "type": "array"
    },
    "rationale": {
      "default": "",
      "title": "Rationale",
      "type": "string"
    },
    "target_paths": {
      "default": [],
      "items": {
        "type": "string"
      },
      "title": "Target Paths",
      "type": "array"
    },
    "version": {
      "const": "v1",
      "default": "v1",
      "title": "Version",
      "type": "string"
    }
  },
  "title": "StructuredOutputProjectionSpec",
  "type": "object"
}
```

</details>

<a id="model-toolcall-input"></a>
### Model: ToolCall-Input

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `details` |  |  | req | [ToolCallDetails-Input](#model-toolcalldetails-input) |
|  | `actual_cost_provider` |  | opt | `string` (nullable) |
|  | `actual_cost_usd` |  | opt | `number` (nullable) |
|  | `cost_usd` |  | opt | `number` (nullable) |
|  | `execution` |  | opt | [ToolExecutionFacts](#model-toolexecutionfacts) (nullable) |
|  |  | `elapsed_ms` | opt | `number` (nullable) |
|  |  | `finished_at` | opt | `string` (format: date-time; nullable) |
|  |  | `started_at` | opt | `string` (format: date-time; nullable) |
|  |  | `ttft_ms` | opt | `number` (nullable) |
|  | `extra` |  | opt | `object` (nullable) |
|  | `reference_cost_usd` |  | opt | `number` (nullable) |
|  | `request_hash` |  | req | `string` |
|  | `request_payload` |  | opt | [JsonValue-Input](#model-jsonvalue-input) (nullable) |
|  | `response_hash` |  | opt | `string` (nullable) |
|  | `response_payload` |  | opt | [JsonValue-Input](#model-jsonvalue-input) (nullable) |
|  | `result_policy` |  | opt | [ToolResultPolicy](#model-toolresultpolicy) (default: log_only) |
|  | `results` |  | opt | array[[ToolResult-Input](#model-toolresult-input)] (default: []) |
|  |  | `index` | req | `integer` |
|  |  | `raw` | opt | [JsonValue-Input](#model-jsonvalue-input) (nullable) |
|  |  | `result_id` | req | `string` |
| `issued_at` |  |  | req | `string` (format: date-time) |
| `outcome` |  |  | req | [ToolCallOutcome](#model-toolcalloutcome) |
| `receipt_id` |  |  | req | `string` |
| `session_id` |  |  | req | `string` (format: uuid) |
| `tool` |  |  | req | `string` (enum: [search_web, search_ai, fetch_page, embed_text, rerank, decision_query, llm_chat, test_tool, tooling_info]) |
| `uid` |  |  | req | `integer` |

<details>
<summary>JSON schema</summary>

```json
{
  "description": "Immutable audit trail for a tool invocation.",
  "properties": {
    "details": {
      "$ref": "#/components/schemas/ToolCallDetails-Input"
    },
    "issued_at": {
      "format": "date-time",
      "title": "Issued At",
      "type": "string"
    },
    "outcome": {
      "$ref": "#/components/schemas/ToolCallOutcome"
    },
    "receipt_id": {
      "title": "Receipt Id",
      "type": "string"
    },
    "session_id": {
      "format": "uuid",
      "title": "Session Id",
      "type": "string"
    },
    "tool": {
      "enum": [
        "search_web",
        "search_ai",
        "fetch_page",
        "embed_text",
        "rerank",
        "decision_query",
        "llm_chat",
        "test_tool",
        "tooling_info"
      ],
      "title": "Tool",
      "type": "string"
    },
    "uid": {
      "title": "Uid",
      "type": "integer"
    }
  },
  "required": [
    "receipt_id",
    "session_id",
    "uid",
    "tool",
    "issued_at",
    "outcome",
    "details"
  ],
  "title": "ToolCall",
  "type": "object"
}
```

</details>

<a id="model-toolcalldetails-input"></a>
### Model: ToolCallDetails-Input

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `actual_cost_provider` |  |  | opt | `string` (nullable) |
| `actual_cost_usd` |  |  | opt | `number` (nullable) |
| `cost_usd` |  |  | opt | `number` (nullable) |
| `execution` |  |  | opt | [ToolExecutionFacts](#model-toolexecutionfacts) (nullable) |
|  | `elapsed_ms` |  | opt | `number` (nullable) |
|  | `finished_at` |  | opt | `string` (format: date-time; nullable) |
|  | `started_at` |  | opt | `string` (format: date-time; nullable) |
|  | `ttft_ms` |  | opt | `number` (nullable) |
| `extra` |  |  | opt | `object` (nullable) |
| `reference_cost_usd` |  |  | opt | `number` (nullable) |
| `request_hash` |  |  | req | `string` |
| `request_payload` |  |  | opt | [JsonValue-Input](#model-jsonvalue-input) (nullable) |
| `response_hash` |  |  | opt | `string` (nullable) |
| `response_payload` |  |  | opt | [JsonValue-Input](#model-jsonvalue-input) (nullable) |
| `result_policy` |  |  | opt | [ToolResultPolicy](#model-toolresultpolicy) (default: log_only) |
| `results` |  |  | opt | array[[ToolResult-Input](#model-toolresult-input)] (default: []) |
|  | `index` |  | req | `integer` |
|  | `raw` |  | opt | [JsonValue-Input](#model-jsonvalue-input) (nullable) |
|  | `result_id` |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "description": "Supplemental details stored alongside a tool call receipt.",
  "properties": {
    "actual_cost_provider": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Actual Cost Provider"
    },
    "actual_cost_usd": {
      "anyOf": [
        {
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Actual Cost Usd"
    },
    "cost_usd": {
      "anyOf": [
        {
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Cost Usd"
    },
    "execution": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/ToolExecutionFacts"
        },
        {
          "type": "null"
        }
      ]
    },
    "extra": {
      "anyOf": [
        {
          "additionalProperties": {
            "$ref": "#/components/schemas/JsonValue-Input"
          },
          "type": "object"
        },
        {
          "type": "null"
        }
      ],
      "title": "Extra"
    },
    "reference_cost_usd": {
      "anyOf": [
        {
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Reference Cost Usd"
    },
    "request_hash": {
      "title": "Request Hash",
      "type": "string"
    },
    "request_payload": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/JsonValue-Input"
        },
        {
          "type": "null"
        }
      ]
    },
    "response_hash": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Response Hash"
    },
    "response_payload": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/JsonValue-Input"
        },
        {
          "type": "null"
        }
      ]
    },
    "result_policy": {
      "$ref": "#/components/schemas/ToolResultPolicy",
      "default": "log_only"
    },
    "results": {
      "default": [],
      "items": {
        "$ref": "#/components/schemas/ToolResult-Input"
      },
      "title": "Results",
      "type": "array"
    }
  },
  "required": [
    "request_hash"
  ],
  "title": "ToolCallDetails",
  "type": "object"
}
```

</details>

<a id="model-toolcalloutcome"></a>
### Model: ToolCallOutcome

(no documented fields)

<details>
<summary>JSON schema</summary>

```json
{
  "description": "High-level outcome for a tool invocation.",
  "enum": [
    "ok",
    "provider_error",
    "budget_exceeded",
    "internal_error",
    "timeout"
  ],
  "title": "ToolCallOutcome",
  "type": "string"
}
```

</details>

<a id="model-toolexecutionfacts"></a>
### Model: ToolExecutionFacts

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `elapsed_ms` |  |  | opt | `number` (nullable) |
| `finished_at` |  |  | opt | `string` (format: date-time; nullable) |
| `started_at` |  |  | opt | `string` (format: date-time; nullable) |
| `ttft_ms` |  |  | opt | `number` (nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "description": "Execution facts captured at the private tool runtime boundary.",
  "properties": {
    "elapsed_ms": {
      "anyOf": [
        {
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Elapsed Ms"
    },
    "finished_at": {
      "anyOf": [
        {
          "format": "date-time",
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Finished At"
    },
    "started_at": {
      "anyOf": [
        {
          "format": "date-time",
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Started At"
    },
    "ttft_ms": {
      "anyOf": [
        {
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Ttft Ms"
    }
  },
  "title": "ToolExecutionFacts",
  "type": "object"
}
```

</details>

<a id="model-toolresult-input"></a>
### Model: ToolResult-Input

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `index` |  |  | req | `integer` |
| `raw` |  |  | opt | [JsonValue-Input](#model-jsonvalue-input) (nullable) |
| `result_id` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "description": "Structured representation of a tool result for auditing.",
  "properties": {
    "index": {
      "title": "Index",
      "type": "integer"
    },
    "raw": {
      "anyOf": [
        {
          "$ref": "#/components/schemas/JsonValue-Input"
        },
        {
          "type": "null"
        }
      ]
    },
    "result_id": {
      "title": "Result Id",
      "type": "string"
    }
  },
  "required": [
    "index",
    "result_id"
  ],
  "title": "ToolResult",
  "type": "object"
}
```

</details>

<a id="model-toolresultpolicy"></a>
### Model: ToolResultPolicy

(no documented fields)

<details>
<summary>JSON schema</summary>

```json
{
  "description": "Indicates whether tool results can be cited.",
  "enum": [
    "referenceable",
    "log_only"
  ],
  "title": "ToolResultPolicy",
  "type": "string"
}
```

</details>

<a id="model-toolusagesummary"></a>
### Model: ToolUsageSummary

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `actual_cost_by_provider` |  |  | opt | `object` |
| `actual_total_cost_usd` |  |  | opt | `number` (nullable) |
| `decision_reference_cost_by_provider` |  |  | opt | `object` |
| `embedding` |  |  | opt | [EmbeddingToolUsageSummary](#model-embeddingtoolusagesummary) |
|  | `actual_cost` |  | opt | `number` (nullable) |
|  | `call_count` |  | opt | `integer` (default: 0) |
|  | `cost` |  | opt | `number` (default: 0.0) |
|  | `reference_cost` |  | opt | `number` (default: 0.0) |
| `embedding_cost` |  |  | opt | `number` (default: 0.0) |
| `llm` |  |  | opt | [LlmUsageSummary](#model-llmusagesummary) |
|  | `actual_cost` |  | opt | `number` (nullable) |
|  | `call_count` |  | opt | `integer` (default: 0) |
|  | `completion_tokens` |  | opt | `integer` (default: 0) |
|  | `cost` |  | opt | `number` (default: 0.0) |
|  | `prompt_tokens` |  | opt | `integer` (default: 0) |
|  | `providers` |  | opt | `object` |
|  | `reasoning_tokens` |  | opt | `integer` (default: 0) |
|  | `reference_cost` |  | opt | `number` (default: 0.0) |
|  | `total_tokens` |  | opt | `integer` (default: 0) |
| `llm_cost` |  |  | opt | `number` (default: 0.0) |
| `reference_cost_by_provider` |  |  | opt | `object` |
| `reference_total_cost_usd` |  |  | opt | `number` (default: 0.0) |
| `rerank_reference_cost_by_provider` |  |  | opt | `object` |
| `search_tool` |  |  | opt | [SearchToolUsageSummary](#model-searchtoolusagesummary) |
|  | `actual_cost` |  | opt | `number` (nullable) |
|  | `call_count` |  | opt | `integer` (default: 0) |
|  | `cost` |  | opt | `number` (default: 0.0) |
|  | `reference_cost` |  | opt | `number` (default: 0.0) |
| `search_tool_cost` |  |  | opt | `number` (default: 0.0) |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "actual_cost_by_provider": {
      "additionalProperties": {
        "type": "number"
      },
      "title": "Actual Cost By Provider",
      "type": "object"
    },
    "actual_total_cost_usd": {
      "anyOf": [
        {
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Actual Total Cost Usd"
    },
    "decision_reference_cost_by_provider": {
      "additionalProperties": {
        "type": "number"
      },
      "title": "Decision Reference Cost By Provider",
      "type": "object"
    },
    "embedding": {
      "$ref": "#/components/schemas/EmbeddingToolUsageSummary"
    },
    "embedding_cost": {
      "default": 0.0,
      "title": "Embedding Cost",
      "type": "number"
    },
    "llm": {
      "$ref": "#/components/schemas/LlmUsageSummary"
    },
    "llm_cost": {
      "default": 0.0,
      "title": "Llm Cost",
      "type": "number"
    },
    "reference_cost_by_provider": {
      "additionalProperties": {
        "type": "number"
      },
      "title": "Reference Cost By Provider",
      "type": "object"
    },
    "reference_total_cost_usd": {
      "default": 0.0,
      "title": "Reference Total Cost Usd",
      "type": "number"
    },
    "rerank_reference_cost_by_provider": {
      "additionalProperties": {
        "type": "number"
      },
      "title": "Rerank Reference Cost By Provider",
      "type": "object"
    },
    "search_tool": {
      "$ref": "#/components/schemas/SearchToolUsageSummary"
    },
    "search_tool_cost": {
      "default": 0.0,
      "title": "Search Tool Cost",
      "type": "number"
    }
  },
  "title": "ToolUsageSummary",
  "type": "object"
}
```

</details>

<a id="model-topicgatemodel"></a>
### Model: TopicGateModel

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `criteria` |  |  | opt | array[[CriterionAssessmentModel](#model-criterionassessmentmodel)] (default: []) |
|  | `aggregate_score` |  | req | `number` |
|  | `criterion_evaluations` |  | req | array[[CriterionEvaluationModel](#model-criterionevaluationmodel) (nullable)] |
|  |  | `citations` | opt | array[[CitationModel](#model-citationmodel)] (default: []) |
|  |  | `internal_metadata` | opt | `object` (nullable) |
|  |  | `justification` | req | `string` |
|  |  | `spans` | opt | array[[SpanModel](#model-spanmodel)] (default: []) |
|  |  | `verdict` | req | `integer` |
|  | `criterion_id` |  | req | `string` |
|  | `verdict_options` |  | req | array[[VerdictOptionModel](#model-verdictoptionmodel)] |
|  |  | `description` | req | `string` |
|  |  | `value` | req | `integer` |
| `score` |  |  | opt | `number` (nullable) |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "criteria": {
      "default": [],
      "items": {
        "$ref": "#/components/schemas/CriterionAssessmentModel"
      },
      "title": "Criteria",
      "type": "array"
    },
    "score": {
      "anyOf": [
        {
          "type": "number"
        },
        {
          "type": "null"
        }
      ],
      "title": "Score"
    }
  },
  "title": "TopicGateModel",
  "type": "object"
}
```

</details>

<a id="model-uploadscriptrequest"></a>
### Model: UploadScriptRequest

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `script_b64` |  |  | req | `string` |
| `sha256` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "script_b64": {
      "title": "Script B64",
      "type": "string"
    },
    "sha256": {
      "title": "Sha256",
      "type": "string"
    }
  },
  "required": [
    "script_b64",
    "sha256"
  ],
  "title": "UploadScriptRequest",
  "type": "object"
}
```

</details>

<a id="model-usagemodel"></a>
### Model: UsageModel

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `by_provider` |  |  | opt | `object` |
| `call_count` |  |  | req | `integer` |
| `total_completion_tokens` |  |  | req | `integer` |
| `total_prompt_tokens` |  |  | req | `integer` |
| `total_tokens` |  |  | req | `integer` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "by_provider": {
      "additionalProperties": {
        "additionalProperties": {
          "$ref": "#/components/schemas/UsageModelEntry"
        },
        "type": "object"
      },
      "title": "By Provider",
      "type": "object"
    },
    "call_count": {
      "minimum": 0.0,
      "title": "Call Count",
      "type": "integer"
    },
    "total_completion_tokens": {
      "minimum": 0.0,
      "title": "Total Completion Tokens",
      "type": "integer"
    },
    "total_prompt_tokens": {
      "minimum": 0.0,
      "title": "Total Prompt Tokens",
      "type": "integer"
    },
    "total_tokens": {
      "minimum": 0.0,
      "title": "Total Tokens",
      "type": "integer"
    }
  },
  "required": [
    "total_prompt_tokens",
    "total_completion_tokens",
    "total_tokens",
    "call_count"
  ],
  "title": "UsageModel",
  "type": "object"
}
```

</details>

<a id="model-usagemodelentry"></a>
### Model: UsageModelEntry

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `call_count` |  |  | req | `integer` |
| `completion_tokens` |  |  | req | `integer` |
| `prompt_tokens` |  |  | req | `integer` |
| `total_tokens` |  |  | req | `integer` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "call_count": {
      "minimum": 0.0,
      "title": "Call Count",
      "type": "integer"
    },
    "completion_tokens": {
      "minimum": 0.0,
      "title": "Completion Tokens",
      "type": "integer"
    },
    "prompt_tokens": {
      "minimum": 0.0,
      "title": "Prompt Tokens",
      "type": "integer"
    },
    "total_tokens": {
      "minimum": 0.0,
      "title": "Total Tokens",
      "type": "integer"
    }
  },
  "required": [
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "call_count"
  ],
  "title": "UsageModelEntry",
  "type": "object"
}
```

</details>

<a id="model-validationerror"></a>
### Model: ValidationError

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `ctx` |  |  | opt | `object` |
| `input` |  |  | opt | `object` |
| `loc` |  |  | req | array[anyOf: `string` OR `integer`] |
| `msg` |  |  | req | `string` |
| `type` |  |  | req | `string` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "ctx": {
      "title": "Context",
      "type": "object"
    },
    "input": {
      "title": "Input"
    },
    "loc": {
      "items": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "integer"
          }
        ]
      },
      "title": "Location",
      "type": "array"
    },
    "msg": {
      "title": "Message",
      "type": "string"
    },
    "type": {
      "title": "Error Type",
      "type": "string"
    }
  },
  "required": [
    "loc",
    "msg",
    "type"
  ],
  "title": "ValidationError",
  "type": "object"
}
```

</details>

<a id="model-verdictoptionmodel"></a>
### Model: VerdictOptionModel

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `description` |  |  | req | `string` |
| `value` |  |  | req | `integer` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "description": {
      "title": "Description",
      "type": "string"
    },
    "value": {
      "title": "Value",
      "type": "integer"
    }
  },
  "required": [
    "value",
    "description"
  ],
  "title": "VerdictOptionModel",
  "type": "object"
}
```

</details>

<a id="model-weightsresponse"></a>
### Model: WeightsResponse

| 1st level | 2nd level | 3rd level | Req | Notes |
| --- | --- | --- | --- | --- |
| `champion_uid` |  |  | opt | `integer` (nullable) |
| `weights` |  |  | req | `object` |

<details>
<summary>JSON schema</summary>

```json
{
  "properties": {
    "champion_uid": {
      "anyOf": [
        {
          "type": "integer"
        },
        {
          "type": "null"
        }
      ],
      "title": "Champion Uid"
    },
    "weights": {
      "additionalProperties": {
        "type": "number"
      },
      "title": "Weights",
      "type": "object"
    }
  },
  "required": [
    "weights"
  ],
  "title": "WeightsResponse",
  "type": "object"
}
```

</details>
